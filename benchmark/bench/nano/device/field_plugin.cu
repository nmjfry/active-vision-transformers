// TensorRT 8.2 plugin "FieldIntegral" (bench latency on the Jetson Nano, sm_53): the integral image of a look's field, as the
// avit package builds it (fovea.Fovea.tokens, and the benchmark's token cut, bench/job/tokens.py ValidGlimpser.field): the
// 1,280 px window of the scene zero-padded by 640 px around the fixation, padded with a zero first row and column, then cumsum along
// columns (dim -1) and along rows (dim -2), in int32. TensorRT 8.2 runs ONNX CumSum as a loop over the rows (about 100 ms a look on
// the Nano), so the exported graphs call this kernel instead. Inputs: scene (B, 3, H, W) int32, fix (B, 2) int32 (x, y). Output:
// (B, 3, 1281 * 1281) int32, row-major, bit-identical to the package's int32 cumsums.
// Kernel 1: one block per (row, channel, batch) cuts the window row and scans it (a block scan by warp shuffles).
// Kernel 2: one thread per (column, channel, batch) scans down the rows in place, 8 rows of loads in flight.
// build (on the Nano): nvcc -O3 -arch=sm_53 -shared -Xcompiler -fPIC -I/usr/include/aarch64-linux-gnu -o libfieldintegral.so field_plugin.cu -lnvinfer
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstring>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace fieldint {
constexpr int FIELD = 1280, HALF = 640, W1 = FIELD + 1;
constexpr int T1 = 256, ITEMS = 6;  // 1,536 >= 1,281 items per row
static_assert(T1 * ITEMS >= W1, "row block too small");

__global__ void rowScan(const int* __restrict__ scene, const int* __restrict__ fix, int* __restrict__ out, int H, int W) {
    const int i = blockIdx.x, c = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
    __shared__ int buf[T1 * ITEMS];
    __shared__ int warpSums[T1 / 32];
    const int fx = fix[2 * b], fy = fix[2 * b + 1];
    const int y = fy - HALF + i - 1;
    const bool rowIn = i >= 1 && y >= 0 && y < H;
    const int* srow = scene + (((size_t)b * 3 + c) * H + (rowIn ? y : 0)) * W;
    for (int k = 0; k < ITEMS; ++k) {                  // coalesced cut of the window row into shared memory
        const int j = k * T1 + tid;
        int v = 0;
        if (rowIn && j >= 1 && j < W1) {
            const int x = fx - HALF + j - 1;
            if (x >= 0 && x < W) v = srow[x];
        }
        buf[j] = v;
    }
    __syncthreads();
    int run[ITEMS], sum = 0;
    for (int k = 0; k < ITEMS; ++k) { sum += buf[tid * ITEMS + k]; run[k] = sum; }
    const int lane = tid & 31, warp = tid >> 5;
    int incl = sum;
    for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += n; }
    if (lane == 31) warpSums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int ws = lane < T1 / 32 ? warpSums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, ws, o); if (lane >= o) ws += n; }
        if (lane < T1 / 32) warpSums[lane] = ws;
    }
    __syncthreads();
    const int offset = incl - sum + (warp > 0 ? warpSums[warp - 1] : 0);
    for (int k = 0; k < ITEMS; ++k) buf[tid * ITEMS + k] = run[k] + offset;
    __syncthreads();
    int* orow = out + (((size_t)b * 3 + c) * W1 + i) * W1;
    for (int k = 0; k < ITEMS; ++k) { const int j = k * T1 + tid; if (j < W1) orow[j] = buf[j]; }
}

__global__ void colScan(int* __restrict__ out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y, b = blockIdx.z;
    if (j >= W1) return;
    int* col = out + ((size_t)b * 3 + c) * W1 * W1 + j;
    int acc = 0, i = 0;
    for (; i + 8 <= W1; i += 8) {
        int r[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = col[(size_t)(i + k) * W1];
#pragma unroll
        for (int k = 0; k < 8; ++k) { acc += r[k]; col[(size_t)(i + k) * W1] = acc; }
    }
    for (; i < W1; ++i) { acc += col[(size_t)i * W1]; col[(size_t)i * W1] = acc; }
}

const char* NAME = "FieldIntegral";
const char* VERSION = "1";
}  // namespace fieldint
using namespace fieldint;

class FieldIntegral : public IPluginV2DynamicExt {
   public:
    FieldIntegral() = default;
    IPluginV2DynamicExt* clone() const noexcept override { auto* p = new FieldIntegral(); p->setPluginNamespace(ns_.c_str()); return p; }
    DimsExprs getOutputDimensions(int, const DimsExprs* in, int, IExprBuilder& eb) noexcept override {
        DimsExprs d; d.nbDims = 3; d.d[0] = in[0].d[0]; d.d[1] = in[0].d[1]; d.d[2] = eb.constant(W1 * W1); return d;
    }
    bool supportsFormatCombination(int pos, const PluginTensorDesc* io, int, int) noexcept override {
        return io[pos].type == DataType::kINT32 && io[pos].format == TensorFormat::kLINEAR;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int, const DynamicPluginTensorDesc*, int) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int, const PluginTensorDesc*, int) const noexcept override { return 0; }
    int enqueue(const PluginTensorDesc* inDesc, const PluginTensorDesc*, const void* const* in, void* const* out, void*,
                cudaStream_t stream) noexcept override {
        const int B = inDesc[0].dims.d[0], H = inDesc[0].dims.d[2], W = inDesc[0].dims.d[3];
        rowScan<<<dim3(W1, 3, B), T1, 0, stream>>>(static_cast<const int*>(in[0]), static_cast<const int*>(in[1]), static_cast<int*>(out[0]), H, W);
        colScan<<<dim3((W1 + 127) / 128, 3, B), 128, 0, stream>>>(static_cast<int*>(out[0]));
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    DataType getOutputDataType(int, const DataType*, int) const noexcept override { return DataType::kINT32; }
    const char* getPluginType() const noexcept override { return NAME; }
    const char* getPluginVersion() const noexcept override { return VERSION; }
    int getNbOutputs() const noexcept override { return 1; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}
    void destroy() noexcept override { delete this; }
    void setPluginNamespace(const char* n) noexcept override { ns_ = n; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }

   private:
    std::string ns_;
};

class FieldIntegralCreator : public IPluginCreator {
   public:
    FieldIntegralCreator() { fc_.nbFields = 0; fc_.fields = nullptr; }
    const char* getPluginName() const noexcept override { return NAME; }
    const char* getPluginVersion() const noexcept override { return VERSION; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override { auto* p = new FieldIntegral(); p->setPluginNamespace(ns_.c_str()); return p; }
    IPluginV2* deserializePlugin(const char*, const void*, size_t) noexcept override { auto* p = new FieldIntegral(); p->setPluginNamespace(ns_.c_str()); return p; }
    void setPluginNamespace(const char* n) noexcept override { ns_ = n; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }

   private:
    PluginFieldCollection fc_;
    std::string ns_;
};

REGISTER_TENSORRT_PLUGIN(FieldIntegralCreator);

// "WindowIntegral": the integral image of a fixed window of an image, as avit tokensets.box_tokens builds it for a look of
// token sets (the looks of several fixations, policy Obj-MF-Overlap): the window [x0, x0 + width) x [y0, y0 + height) of the image (zeros
// outside it), padded with a zero first row and column, then cumsum along columns and along rows, in int32. The window is fixed by
// the look's boxes, so it comes as the node's attributes x0, y0, width, height. Input: img (B, 3, H, W) int32. Output:
// (B, 3, (height + 1) * (width + 1)) int32.
namespace winint {
constexpr int T = 256, MAX_ITEMS = 24;     // rows up to 6,144 px

__global__ void rowScan(const int* __restrict__ img, int* __restrict__ out, int H, int W, int x0, int y0, int W1, int items) {
    extern __shared__ int buf[];
    __shared__ int warpSums[T / 32];
    const int i = blockIdx.x, c = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
    const int y = y0 + i - 1;
    const bool rowIn = i >= 1 && y >= 0 && y < H;
    const int* srow = img + (((size_t)b * 3 + c) * H + (rowIn ? y : 0)) * W;
    for (int k = 0; k < items; ++k) {
        const int j = k * T + tid;
        int v = 0;
        if (rowIn && j >= 1 && j < W1) {
            const int x = x0 + j - 1;
            if (x >= 0 && x < W) v = srow[x];
        }
        buf[j] = v;
    }
    __syncthreads();
    int run[MAX_ITEMS], sum = 0;
    for (int k = 0; k < items; ++k) { sum += buf[tid * items + k]; run[k] = sum; }
    const int lane = tid & 31, warp = tid >> 5;
    int incl = sum;
    for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += n; }
    if (lane == 31) warpSums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int ws = lane < T / 32 ? warpSums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, ws, o); if (lane >= o) ws += n; }
        if (lane < T / 32) warpSums[lane] = ws;
    }
    __syncthreads();
    const int offset = incl - sum + (warp > 0 ? warpSums[warp - 1] : 0);
    for (int k = 0; k < items; ++k) buf[tid * items + k] = run[k] + offset;
    __syncthreads();
    int* orow = out + ((size_t)(b * 3 + c) * gridDim.x + i) * W1;
    for (int k = 0; k < items; ++k) { const int j = k * T + tid; if (j < W1) orow[j] = buf[j]; }
}

__global__ void colScan(int* __restrict__ out, int H1, int W1) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y, b = blockIdx.z;
    if (j >= W1) return;
    int* col = out + ((size_t)b * 3 + c) * H1 * W1 + j;
    int acc = 0, i = 0;
    for (; i + 8 <= H1; i += 8) {
        int r[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = col[(size_t)(i + k) * W1];
#pragma unroll
        for (int k = 0; k < 8; ++k) { acc += r[k]; col[(size_t)(i + k) * W1] = acc; }
    }
    for (; i < H1; ++i) { acc += col[(size_t)i * W1]; col[(size_t)i * W1] = acc; }
}

const char* NAME = "WindowIntegral";
const char* VERSION = "1";
}  // namespace winint

class WindowIntegral : public IPluginV2DynamicExt {
   public:
    WindowIntegral(int x0, int y0, int w, int h) : x0_(x0), y0_(y0), w_(w), h_(h) {}
    IPluginV2DynamicExt* clone() const noexcept override { auto* p = new WindowIntegral(x0_, y0_, w_, h_); p->setPluginNamespace(ns_.c_str()); return p; }
    DimsExprs getOutputDimensions(int, const DimsExprs* in, int, IExprBuilder& eb) noexcept override {
        DimsExprs d; d.nbDims = 3; d.d[0] = in[0].d[0]; d.d[1] = in[0].d[1]; d.d[2] = eb.constant((h_ + 1) * (w_ + 1)); return d;
    }
    bool supportsFormatCombination(int pos, const PluginTensorDesc* io, int, int) noexcept override {
        return io[pos].type == DataType::kINT32 && io[pos].format == TensorFormat::kLINEAR;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int, const DynamicPluginTensorDesc*, int) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int, const PluginTensorDesc*, int) const noexcept override { return 0; }
    int enqueue(const PluginTensorDesc* inDesc, const PluginTensorDesc*, const void* const* in, void* const* out, void*,
                cudaStream_t stream) noexcept override {
        const int B = inDesc[0].dims.d[0], H = inDesc[0].dims.d[2], W = inDesc[0].dims.d[3];
        const int W1 = w_ + 1, H1 = h_ + 1, items = (W1 + winint::T - 1) / winint::T;
        if (items > winint::MAX_ITEMS) return 1;
        winint::rowScan<<<dim3(H1, 3, B), winint::T, items * winint::T * sizeof(int), stream>>>(
            static_cast<const int*>(in[0]), static_cast<int*>(out[0]), H, W, x0_, y0_, W1, items);
        winint::colScan<<<dim3((W1 + 127) / 128, 3, B), 128, 0, stream>>>(static_cast<int*>(out[0]), H1, W1);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    DataType getOutputDataType(int, const DataType*, int) const noexcept override { return DataType::kINT32; }
    const char* getPluginType() const noexcept override { return winint::NAME; }
    const char* getPluginVersion() const noexcept override { return winint::VERSION; }
    int getNbOutputs() const noexcept override { return 1; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 4 * sizeof(int); }
    void serialize(void* buffer) const noexcept override { int v[4] = {x0_, y0_, w_, h_}; std::memcpy(buffer, v, sizeof(v)); }
    void destroy() noexcept override { delete this; }
    void setPluginNamespace(const char* n) noexcept override { ns_ = n; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }

   private:
    int x0_, y0_, w_, h_;
    std::string ns_;
};

class WindowIntegralCreator : public IPluginCreator {
   public:
    WindowIntegralCreator() {
        attrs_ = {PluginField("x0", nullptr, PluginFieldType::kINT32, 1), PluginField("y0", nullptr, PluginFieldType::kINT32, 1),
                  PluginField("width", nullptr, PluginFieldType::kINT32, 1), PluginField("height", nullptr, PluginFieldType::kINT32, 1)};
        fc_.nbFields = attrs_.size(); fc_.fields = attrs_.data();
    }
    const char* getPluginName() const noexcept override { return winint::NAME; }
    const char* getPluginVersion() const noexcept override { return winint::VERSION; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection* fc) noexcept override {
        int v[4] = {0, 0, 0, 0};
        const char* names[4] = {"x0", "y0", "width", "height"};
        for (int i = 0; i < fc->nbFields; ++i)
            for (int k = 0; k < 4; ++k)
                if (!std::strcmp(fc->fields[i].name, names[k])) v[k] = *static_cast<const int*>(fc->fields[i].data);
        auto* p = new WindowIntegral(v[0], v[1], v[2], v[3]); p->setPluginNamespace(ns_.c_str()); return p;
    }
    IPluginV2* deserializePlugin(const char*, const void* data, size_t) noexcept override {
        int v[4]; std::memcpy(v, data, sizeof(v));
        auto* p = new WindowIntegral(v[0], v[1], v[2], v[3]); p->setPluginNamespace(ns_.c_str()); return p;
    }
    void setPluginNamespace(const char* n) noexcept override { ns_ = n; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }

   private:
    std::vector<PluginField> attrs_;
    PluginFieldCollection fc_;
    std::string ns_;
};

REGISTER_TENSORRT_PLUGIN(WindowIntegralCreator);
