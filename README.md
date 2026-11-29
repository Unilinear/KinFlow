# KinFlow: Kinship Flow Matching for Diverse and Family-Consistent Child Face Synthesis

KinFlow generates plausible, fictional sibling portraits from two parent portraits. A guided flow sampler draws a child identity embedding; a frozen PuLID and SDXL-Lightning renderer turns it into a 1024×1024 image. This repository is the inference-only demo.

## Installation

Use Linux, Python 3.10–3.12, and an NVIDIA GPU (16 GB VRAM or more recommended). Install a PyTorch CUDA build supported by your driver and GPU. The commands below use CUDA 12.8, including support for NVIDIA Blackwell GPUs. Allow disk space for several gigabytes of backbone weights on first run.

```sh
git clone https://github.com/Unilinear/KinFlow.git
cd KinFlow
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

No changes to Diffusers are required. If InsightFace only reports a CPU provider, reinstall the GPU ONNX Runtime wheel last (`python -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.23.2`); the two ONNX Runtime wheels share an import namespace. On Linux, OpenCV may also require the system `libGL` and `libglib2.0` libraries.

## Pretrained weights

The default command downloads `kinflow_fp16.safetensors` to `./weights/` and verifies its SHA-256 checksum. You can instead fetch an asset manually from [v1.0.0](https://github.com/Unilinear/KinFlow/releases/tag/v1.0.0) and pass `--checkpoint /path/to/file`. A pure PyTorch `.pt` state dictionary is also accepted. Both release files use FP32 arithmetic for flow sampling.

| Asset | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| [kinflow_fp16.safetensors](https://github.com/Unilinear/KinFlow/releases/download/v1.0.0/kinflow_fp16.safetensors) | 15,783,112 (15.8 MB) | `5a6f2ba0626800c99f5aedaf72c476eb807d53c5ca7cb8ca85e6659cb836511c` |
| [kinflow_fp32.safetensors](https://github.com/Unilinear/KinFlow/releases/download/v1.0.0/kinflow_fp32.safetensors) | 31,561,960 (31.6 MB) | `f44a62fc44996837cc8f7b0dc478c9d58e19072ddbe2e32fa1632c76b1c3ff4a` |

On first use, KinFlow downloads the frozen [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), [SDXL-Lightning four-step UNet](https://huggingface.co/ByteDance/SDXL-Lightning), [PuLID v1](https://huggingface.co/guozinan/PuLID), [EVA02-CLIP-L-14-336](https://huggingface.co/QuanSun/EVA-CLIP) and [InsightFace antelopev2](https://huggingface.co/DIAMONIK7777/antelopev2) through the Hugging Face Hub. Face alignment and parsing weights come from facexlib's releases and are cached under `$HF_HOME/kinflow/facexlib` (normally `~/.cache/huggingface/kinflow/facexlib`). Once all files are cached, pass `--local-files-only` or set `HF_HUB_OFFLINE=1`. If you run from another directory, pass `--checkpoint` to reuse your existing KinFlow weights.

## Quick start

Use one clear, front-facing face per input image.

```sh
# One portrait
python demo.py --father father.jpg --mother mother.jpg --gender female --ages 10 --num_samples 1

# Four sibling portraits plus a labeled contact sheet
python demo.py --father father.jpg --mother mother.jpg --checkpoint weights/kinflow_fp16.safetensors --output_dir outputs --num_samples 4 --save_grid

# Adjust identity diversity and family guidance
python demo.py --father father.jpg --mother mother.jpg --sigma 0.9 --cfg_scale 0.9 --save_grid
```

`--num_samples` counts total portraits. By default, ages cycle through `3 10 18 28`, and the prompts alternate male and female. Pass `--gender`, `--ages`, or `--prompt` to change them. The demo writes individual RGB PNGs and, with `--save_grid`, a contact sheet.

| Control | Default |
| --- | ---: |
| Flow noise `--sigma` (σ) | 0.75 |
| Family guidance `--cfg_scale` (w) | 0.85 |
| PuLID identity strength `--id_scale` | 1.2 |
| SDXL text guidance `--sdxl_cfg` | 1.0 |
| `--flow_steps` + `--sdxl_steps` | 4 + 4 |
| Image resolution | 1024×1024 |
| `--seed` | 2026 |

## Acknowledgements and use

KinFlow builds on [PuLID](https://github.com/ToTheBeginning/PuLID), [SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning), [EVA-CLIP](https://github.com/baaivision/EVA), [InsightFace](https://github.com/deepinsight/insightface), and [facexlib](https://github.com/xinntao/facexlib). See [LICENSE](LICENSE) for source notices and consult each model's terms before using its weights, including InsightFace's non-commercial research restrictions.

This demo is intended for research. Use only portraits you have permission to process. Label outputs as synthetic; do not use them to impersonate anyone, identify people, infer biological relationships, or predict what a real child will look like.

```bibtex
@misc{kinflow,
  title = {KinFlow: Kinship Flow Matching for Diverse and Family-Consistent Child Face Synthesis},
  note  = {Bibliographic details will be added upon publication}
}
```
