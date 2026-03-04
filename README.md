# Anime Converter

The `convert.py` script turns a regular scene photo into an anime-style image based on SDXL while trying to preserve composition, pose, and scene details.

## What the script does

- Loads the input photo and fits it to the working resolution using resize + reflect padding.
- Builds control maps (`depth`, `openpose`, `lineart`) via `controlnet_aux`.
- Runs the first generation pass (`SDXL + Multi-ControlNet Img2Img`).
- Optionally runs a second pass (`inpaint`) on detected faces to improve likeness and facial proportions using FaceID PlusV2.
- Removes padding and saves the final image back in the original aspect ratio.

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA (the code explicitly checks `torch.cuda.is_available()`)
- Installed dependencies:
  - `torch`
  - `diffusers`
  - `transformers`
  - `controlnet-aux`
  - `insightface`
  - `opencv-python`
  - `pillow`
  - `numpy`

> On first run, models will be downloaded from Hugging Face.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers controlnet-aux insightface opencv-python pillow numpy
```

If you use a different CUDA version, install the matching PyTorch wheels/index.

## Quick start

```bash
python convert.py \
  --input ./input.jpg \
  --out ./output/anime.png \
  --w 1024 \
  --h 1024 \
  --seed 12345 \
  --steps1 30 \
  --strength1 0.38 \
  --guidance1 5.5 \
  --cn_scales "0.95,1.05,0.85"
```

## Face enhancement mode (second pass)

To additionally refine faces, enable `--do_refine`:

```bash
python convert.py \
  --input ./input.jpg \
  --out ./output/anime_refined.png \
  --do_refine \
  --faceid_scale 0.55 \
  --clip_shortcut_scale 1.2 \
  --steps2 22 \
  --strength2 0.28 \
  --guidance2 5.0 \
  --mask_expand 1.25 \
  --mask_blur 8
```

## Main CLI arguments

### Input/output

- `--input` (required): path to the source photo.
- `--out` (required): path to the output image (`.png`/`.jpg`).

### Resolution and seed

- `--w`, `--h`: target resolution (rounded up to a multiple of 128).
- `--seed`: controls reproducibility.

### Pass 1 (scene)

- `--steps1`: diffusion steps.
- `--strength1`: img2img strength.
- `--guidance1`: CFG scale.
- `--cn_scales`: ControlNet scales in `depth,pose,lineart` format.

### FaceID and inpaint

- `--do_refine`: enable second pass.
- `--faceid_scale`: identity preservation strength.
- `--clip_shortcut_scale`: CLIP shortcut scale for PlusV2.
- `--steps2`, `--strength2`, `--guidance2`: second-pass parameters.
- `--mask_expand`, `--mask_blur`: face mask size and softness.

### Prompts

- `--prompt`: main positive prompt.
- `--negative`: negative prompt.

## Important notes

- The script is GPU-oriented: it will fail without CUDA.
- First startup can take a while because model weights are downloaded.
- VRAM usage is high (SDXL + multiple ControlNets + inpaint). If memory is insufficient, reduce `--w/--h` and/or `--steps*`.

## Output files

- Final result is saved to `--out`.
- A temporary `padded.jpg` file is created in the working directory during processing.
