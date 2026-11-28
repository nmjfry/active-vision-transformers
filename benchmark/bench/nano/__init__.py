"""bench latency on the Jetson Nano: the latency graphs' second device. The Nano (JetPack 4.6, CUDA 10.2, TensorRT 8.2) cannot run the
models' PyTorch code, so each model's look and read are exported here as ONNX graphs (export.py, on this machine's CPU), built there
into float32 TensorRT engines and timed with trtexec as GPU compute time at batch 1, each call a replayed CUDA graph (device/,
run.py). The calls are those FLOPs are counted with (bench/job/flops.py): per look policy, the policy's fixed sequences of looks, and
the read on its own. A model that computes only the tokens inside the scene has one engine per token count its looks take (a
TensorRT engine has fixed shapes, and one engine over a range of counts runs slower than a fixed one), each timed with a real look of
that many tokens; a sequence's per look is the mean of its looks' times. A avit look is two engines, its tokens and encoder
then its canvas update (one engine of the whole look does not always build in the Nano's 4 GB; the two came within 0.3% of one where
both built). Every engine is built alike, with cuBLAS kernels only and 256 MB of scratch; an engine that cannot be built so is built
with 768 MB of scratch (DINOv3-B at 512 x 512) or with cuDNN's kernels too (a probe's lone LayerNorm, the detector), and its record
names it (the same times where both build). Every engine's outputs are checked against PyTorch float32."""
