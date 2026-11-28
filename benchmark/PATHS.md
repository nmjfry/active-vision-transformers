# Settings of a deployment

The code and the documents hold no host or folder of a particular machine. Where one belongs they say `__SET_ME__`. A deployment gives them in two places, and nowhere else:

1. **`BENCH_ROOT`**, an environment variable: the folder on this machine that holds the records, results, job records, viewer files and the settings file below. Every `bench` command needs it (`export BENCH_ROOT=<folder>`).
2. **`$BENCH_ROOT/paths.json`**: one JSON object, key to value, with the keys below. It lives with this machine's records, not with the code. Unknown keys are refused. A key not given keeps `__SET_ME__`, and a command that needs it stops and names it before anything is sent.

## Keys

| Key | What it is | Needed for |
|---|---|---|
| `cluster_host` | SSH host of the Slurm cluster that runs the jobs, as `ssh <host>` reaches it from this machine | `bench run --go`, `bench open` (collecting), `bench add` from the cluster, `bench remove`, `bench protocol` |
| `cluster_root` | Folder on that cluster where the benchmark keeps its code copies, results, logs, shared heads (`heads/`) and protocol files (`protocol/v1/`). The project group should read it | Same |
| `cluster_python` | `bin` folder of the Python environment the jobs run in (`python`, `torchrun`). It needs torch, torchvision, `canvit_pytorch` and `canvit_core`, huggingface_hub, safetensors, PyAV, opencv-python, scikit-image, numpy and Pillow | Every job |
| `cluster_dinov3` | Checkout of facebookresearch/dinov3 on the cluster (its segmentation and depth transforms are imported) | Every job |
| `cluster_davis_eval` | Checkout of davisvideochallenge/davis2017-evaluation on the cluster (its J and F measures) | Tracking jobs |
| `cluster_hf_home` | Hugging Face cache on the cluster. The jobs run offline, so it must hold every teacher's weights (`bench/teachers.py`: DINOv3 ViT-B/16 as `canvit_pytorch` names it, `facebook/PE-Spatial-B16-512`'s `PE-Spatial-B16-512.pt` and `facebook/dinov2-with-registers-base`'s and `nvidia/C-RADIOv3-B`'s `model.safetensors` at the revisions `bench/job/teacher.py` names; iBOT's release, not on Hugging Face, goes in the heads store instead, as `heads/ibot_vitb16/weights/checkpoint_teacher.pth`), the released CanViT-B, its ImageNet-1k probe and the released DINOv3 ADE20K probe, as `canvit_pytorch` names them | Every job |
| `data_davis` | DAVIS 2017 trainval at 480p (`JPEGImages/480p`, `Annotations/480p`, `ImageSets/2017`) | `davis`, `davis_whole` |
| `data_ytvos` | YouTube-VOS 2019 (`train/JPEGImages`, `train/Annotations`) | `ytvos`, `ytvos_whole` |
| `data_mose` | MOSE (`train/JPEGImages`, `train/Annotations`) | `mose`, `mose_whole` |
| `data_ade20k` | `ADEChallengeData2016` | `ade`, `ade_square` |
| `data_imagenet` | ImageNet-1k validation images, one folder per class | `imagenet` |
| `data_nyu` | NYUv2, the BTS split | `nyu` |
| `data_ssv2` | Something-Something V2 (`videos/`, `labels/`) | `ssv2` and its views |
| `data_navi` | Optional: NAVI's correspondence pairs as `tools/prepare_navi.py` writes them from `navi_v1` (`images/`, `xyz/`, `images_square/`, `xyz_square/`, `pairs.json`) | `navi`, `navi_square` |
| `data_spair` | Optional: SPair-71k (`JPEGImages`, `ImageAnnotation`, `PairAnnotation`) | `spair`, `spair_square` |
| `cluster_multinode_libs` | Optional. Library folders, joined by `:`, that NCCL needs between nodes (on the cluster: libfabric and the AWS OFI NCCL plugin) | `bench run --nodes 2` or more |
| `submission_root` | Optional. Folder on the cluster where submitters put model folders (`SUBMISSION.md` section 2). The code only shows it (`bench add --help`): `bench add` reads whatever folder it is given | Submitters |
| `cluster_group` | Optional. The project group on the cluster that must read submitted folders | Submitters |
| `local_gpu_python` | Optional. `bin` folder of a Python environment on this machine with its CUDA GPU, torch (a build for that GPU), `canvit_pytorch` and what the models' code imports | `bench latency` |
| `nano_host` | Optional. SSH host of the Jetson Nano (JetPack 4.6, TensorRT 8.2, CUDA's compiler at /usr/local/cuda/bin/nvcc, clocks locked with `sudo jetson_clocks`) | `bench latency --device nano` |
| `nano_export_python` | Optional. `bin` folder of a Python environment on this machine with torch, `canvit_pytorch`, what the models' code imports, and `onnx`, `onnxslim`, `onnxruntime` | `bench latency --device nano` |
| `cluster2_host`, `cluster2_root` | Optional. A second cluster where SSv2 model-probe jobs are run by hand: its SSH host and its benchmark folder (`models/<folder>`, `results/`). `bench remove` then cancels and deletes there too | Only if used |

Example, to be filled in:

```json
{
 "cluster_host": "__SET_ME__",
 "cluster_root": "__SET_ME__",
 "cluster_python": "__SET_ME__",
 "cluster_dinov3": "__SET_ME__",
 "cluster_davis_eval": "__SET_ME__",
 "cluster_hf_home": "__SET_ME__",
 "data_davis": "__SET_ME__",
 "data_ytvos": "__SET_ME__",
 "data_mose": "__SET_ME__",
 "data_ade20k": "__SET_ME__",
 "data_imagenet": "__SET_ME__",
 "data_nyu": "__SET_ME__",
 "data_ssv2": "__SET_ME__"
}
```

## Where `__SET_ME__` appears in the documents

The documents keep the placeholder; read it as the setting named here.

| Place | Stands for |
|---|---|
| `README.md`, Installation | `BENCH_ROOT` |
| `README.md`, Registering a model; `SUBMISSION.md` section 2, Where the folder goes | `submission_root`; in `chgrp -R __SET_ME__`, `cluster_group` |
| `SUBMISSION.md`, the task table | The task's `data_*` key (with `/train` for YouTube-VOS and MOSE) |
| `SUBMISSION.md` section 1, What the system gives you; `GUIDE.md`, The flow | `cluster_root` (`/protocol/v1`) |
| `GUIDE.md`, Where things live | `BENCH_ROOT`, `cluster_root`, `cluster2_root` |
