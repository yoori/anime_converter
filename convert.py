#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import typing
import time
import argparse
import math
from dataclasses import dataclass

import numpy as np
import cv2
import torch
from PIL import Image, ImageFilter, ImageDraw

from diffusers import (
    ControlNetModel,
    StableDiffusionXLControlNetImg2ImgPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLInpaintPipeline,
    AutoencoderKL,
    AutoencoderTiny,
    EulerDiscreteScheduler,
)
from controlnet_aux import MidasDetector, OpenposeDetector


# lineart detectors can differ by version
try:
    from controlnet_aux import LineartAnimeDetector  # type: ignore
    _HAS_LINEART_ANIME = True
except Exception:
    _HAS_LINEART_ANIME = False
    from controlnet_aux import LineartDetector  # type: ignore


from insightface.app import FaceAnalysis
from insightface.utils import face_align
from transformers import CLIPVisionModelWithProjection


# ---------------------------- MODELS (can be changed) ----------------------------

BASE_MODEL = "cagliostrolab/animagine-xl-3.1"  # SDXL anime base :contentReference[oaicite:1]{index=1}
VAE_MODEL = "madebyollin/sdxl-vae-fp16-fix"  # helps fp16 stability :contentReference[oaicite:2]{index=2}
TINY_VAE_MODEL = "madebyollin/taesdxl"  # helps fp16 stability :contentReference[oaicite:2]{index=2}

CONTROLNET_DEPTH = "diffusers/controlnet-depth-sdxl-1.0"  # :contentReference[oaicite:3]{index=3}
CONTROLNET_OPENPOSE = "xinsir/controlnet-openpose-sdxl-1.0"  # :contentReference[oaicite:4]{index=4}
#CONTROLNET_OPENPOSE = "thibaud/controlnet-openpose-sdxl-1.0"  # :contentReference[oaicite:4]{index=4}
CONTROLNET_LINEART = "r3gm/controlnet-lineart-anime-sdxl-fp16"  # :contentReference[oaicite:5]{index=5}

# FaceID PlusV2 SDXL weights (IP-Adapter-FaceID repo) :contentReference[oaicite:6]{index=6}
FACEID_REPO = "h94/IP-Adapter-FaceID"
FACEID_WEIGHT = "ip-adapter-faceid-plusv2_sdxl.bin"


# ---------------------------- UTILS ----------------------------

def set_seed(seed: int) -> torch.Generator:
  g = torch.Generator(device="cuda")
  g.manual_seed(seed)
  return g


def round128(x: int) -> int:
  return int(math.ceil(x / 128.0) * 128)


def pil_to_np_rgb(img: Image.Image) -> np.ndarray:
  return np.asarray(img.convert("RGB"))


def np_rgb_to_pil(img: np.ndarray) -> Image.Image:
  return Image.fromarray(img.astype(np.uint8), mode="RGB")


@dataclass
class PadMeta:
  orig_w: int
  orig_h: int
  target_w: int
  target_h: int
  new_w: int
  new_h: int
  left: int
  top: int


def resize_with_reflect_pad(
  img: Image.Image,
  target_w: int,
  target_h: int
) -> typing.Tuple[Image.Image, PadMeta]:
  """
  Resize preserving aspect ratio + reflect pad to (target_w,target_h).
  Returns (padded_img, meta).
  """
  orig_w, orig_h = img.size
  scale = min(target_w / orig_w, target_h / orig_h)
  new_w, new_h = max(1, int(orig_w * scale)), max(1, int(orig_h * scale))
  resized = img.resize((new_w, new_h), Image.LANCZOS)

  arr = np.asarray(resized.convert("RGB"))
  pad_w = target_w - new_w
  pad_h = target_h - new_h
  left = pad_w // 2
  right = pad_w - left
  top = pad_h // 2
  bottom = pad_h - top

  arr = np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode="reflect")
  padded = Image.fromarray(arr.astype(np.uint8), mode="RGB")

  meta = PadMeta(
    orig_w=orig_w,
    orig_h=orig_h,
    target_w=target_w,
    target_h=target_h,
    new_w=new_w,
    new_h=new_h,
    left=left,
    top=top,
  )
  return padded, meta


def undo_reflect_pad_and_resize(img: Image.Image, meta: PadMeta) -> Image.Image:
  """Crop away padding using meta, then resize back to original (orig_w,orig_h)."""
  # crop padded -> resized content area
  cropped = img.crop((meta.left, meta.top, meta.left + meta.new_w, meta.top + meta.new_h))
  # resize back to original
  return cropped.resize((meta.orig_w, meta.orig_h), Image.LANCZOS)


@dataclass
class FaceIDPack:
  id_embeds: torch.Tensor  # (2,1,1,512) for ip_adapter_image_embeds
  clip_face_224: Image.Image  # PIL 224x224 for CLIP embeds (PlusV2 shortcut)
  bbox_xyxy: typing.Tuple[int, int, int, int]


def make_face_app() -> FaceAnalysis:
  # If CUDAExecutionProvider isn't available, it will fallback to CPUExecutionProvider.
  app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
  )
  app.prepare(ctx_id=0, det_size=(640, 640))
  return app


def _bbox_area(b):
  return max(0, (b[2]-b[0])) * max(0, (b[3]-b[1]))


def extract_face_packs_from_image(
  face_app: FaceAnalysis,
  img_pil: Image.Image,
  device: torch.device,
  dtype: torch.dtype,
  max_faces: int = 10
) -> typing.List[FaceIDPack]:
  """
  Detect faces on img_pil and return list of FaceIDPack.
  """
  bgr = cv2.cvtColor(np.asarray(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
  faces = face_app.get(bgr)
  if not faces:
      return []

  faces = sorted(faces, key=lambda f: _bbox_area(f.bbox), reverse=True)[:max_faces]

  packs: List[FaceIDPack] = []
  for f in faces:
    x0, y0, x1, y1 = [int(v) for v in f.bbox]

    # FaceID embedding (512)
    emb = torch.from_numpy(f.normed_embedding).float()  # (512,)
    pos = emb[None, None, None, :]                      # (1,1,1,512)
    neg = torch.zeros_like(pos)
    id_embeds = torch.cat([neg, pos], dim=0).to(device=device, dtype=dtype)  # (2,1,1,512)

    # aligned 224 crop for CLIP shortcut (PlusV2)
    aligned_bgr = face_align.norm_crop(bgr, landmark=f.kps, image_size=224)
    aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    clip_face_224 = Image.fromarray(aligned_rgb, mode="RGB")

    packs.append(FaceIDPack(id_embeds=id_embeds, clip_face_224=clip_face_224, bbox_xyxy=(x0, y0, x1, y1)))

  return packs


def build_face_mask(
  size_wh: typing.Tuple[int, int],
  bbox_xyxy: typing.Tuple[int, int, int, int],
  expand: float = 1.6,
  blur: int = 12,
) -> Image.Image:
  """
  Create soft elliptical mask around face bbox for inpaint second pass.
  White=paint, Black=keep.
  """
  w, h = size_wh
  x0, y0, x1, y1 = bbox_xyxy
  cx = (x0 + x1) / 2
  cy = (y0 + y1) / 2
  bw = (x1 - x0) * expand
  bh = (y1 - y0) * expand

  ex0 = int(max(0, cx - bw / 2))
  ey0 = int(max(0, cy - bh / 2))
  ex1 = int(min(w, cx + bw / 2))
  ey1 = int(min(h, cy + bh / 2))

  mask = Image.new("L", (w, h), 0)
  draw = ImageDraw.Draw(mask)
  draw.ellipse([ex0, ey0, ex1, ey1], fill=255)

  if blur > 0:
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur))
  return mask


def prepare_control_images(
  init_img: Image.Image,
  use_lineart_anime: bool = True,
) -> typing.List[Image.Image]:
  """
  depth + openpose + lineart (anime if available)
  controlnet-aux wraps lllyasviel annotators :contentReference[oaicite:9]{index=9}
  """
  midas = MidasDetector.from_pretrained("lllyasviel/Annotators")
  openpose = OpenposeDetector.from_pretrained("lllyasviel/Annotators")

  depth = midas(init_img).convert("RGB")
  pose = openpose(init_img).convert("RGB")

  if use_lineart_anime and _HAS_LINEART_ANIME:
    line = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators")(init_img).convert("RGB")
  else:
    line = LineartDetector.from_pretrained("lllyasviel/Annotators")(init_img).convert("RGB")

  return [depth, pose, line]


def enable_memory_opts(pipe):
  pipe.enable_attention_slicing()
  pipe.enable_vae_slicing()
  pipe.enable_vae_tiling()
  try:
    pipe.enable_xformers_memory_efficient_attention()
  except Exception:
    pass
  #pipe.enable_sequential_cpu_offload()


def ensure_image_encoder(pipe, device, dtype):
  """
  Ensures that pipe.image_encoder is initialized.
  Required for IP-Adapter / FaceID (prepare_ip_adapter_image_embeds).

  Parameters:
      pipe   : diffusers pipeline (SDXL / Inpaint)
      device : torch.device ("cuda")
      dtype  : torch.dtype (torch.float16)
  """
  if getattr(pipe, "image_encoder", None) is not None:
    return  # уже есть, ничего не делаем

  # Для SDXL + IP-Adapter корректный и самый совместимый вариант
  # (работает с FaceID Plus / PlusV2)
  pipe.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
    "openai/clip-vit-large-patch14",
    torch_dtype=dtype,
  ).to(device)

  pipe.image_encoder.eval()


def apply_faceid_plusv2_to_pipe(
  pipe,
  face_pack: FaceIDPack,
  device,
  dtype,
  faceid_scale: float = 0.85,
  shortcut_scale: float = 2.0
):
  """
  1) load FaceID PlusV2 weights
  2) set ip-adapter scale
  3) compute clip_embeds using pipe.image_encoder from 224x224 aligned face
  4) set shortcut=True and shortcut_scale
  """
  ensure_image_encoder(pipe, device, dtype)

  pipe.load_ip_adapter(
    "h94/IP-Adapter-FaceID",
    weight_name="ip-adapter-faceid-plusv2_sdxl.bin",
    subfolder="",
  )
  pipe.set_ip_adapter_scale(faceid_scale)

  face_224 = face_pack.clip_face_224.convert("RGB").resize((224, 224), Image.BICUBIC)

  clip_embeds = pipe.prepare_ip_adapter_image_embeds(
    ip_adapter_image=[face_224],            # PIL list
    ip_adapter_image_embeds=None,
    device=device,
    num_images_per_prompt=1,
    do_classifier_free_guidance=True,
  )[0]

  layer = pipe.unet.encoder_hid_proj.image_projection_layers[0]
  layer.clip_embeds = clip_embeds.to(dtype=dtype)
  layer.shortcut = True
  if hasattr(layer, "shortcut_scale"):
    layer.shortcut_scale = float(shortcut_scale)


# ---------------------------- MAIN ----------------------------

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--input", required=True, help="Путь к исходному фото (сцена).")
  p.add_argument("--out", required=True, help="Путь к выходному png/jpg.")

  p.add_argument("--w", type=int, default=1024)
  p.add_argument("--h", type=int, default=1024)

  p.add_argument("--seed", type=int, default=12345)

  # Pass1 (scene)
  p.add_argument("--steps1", type=int, default=30)
  p.add_argument("--strength1", type=float, default=0.38)
  p.add_argument("--guidance1", type=float, default=5.5)
  p.add_argument("--cn_scales", type=str, default="0.95,1.05,0.85", help="depth,pose,lineart")

  # FaceID
  p.add_argument("--faceid_scale", type=float, default=0.55, help="Сила FaceID (identity).")
  p.add_argument("--clip_shortcut_scale", type=float, default=1.2, help="Сила shortcut для PlusV2 (структура лица).")

  # Pass2 (face inpaint refine)
  p.add_argument("--do_refine", action="store_true", help="Включить 2-й проход inpaint по маске лица.")
  p.add_argument("--steps2", type=int, default=22)
  p.add_argument("--strength2", type=float, default=0.28)
  p.add_argument("--guidance2", type=float, default=5.0)
  p.add_argument("--mask_expand", type=float, default=1.25)
  p.add_argument("--mask_blur", type=int, default=8)

  p.add_argument("--prompt", type=str, default=(
    "anime style, high quality, clean lineart, detailed face, "
    "same pose, same composition, same clothing, same background"
  ))
  p.add_argument("--negative", type=str, default=(
    "lowres, blurry, bad anatomy, extra limbs, different pose, "
    "different clothes, different background, watermark, text"
  ))

  p.add_argument("--save_debug", action="store_true", help="Сохранить depth/pose/line/mask рядом с out.")
  args = p.parse_args()

  if not torch.cuda.is_available():
      raise RuntimeError("CUDA не доступна. Нужна NVIDIA GPU.")

  device = torch.device("cuda")
  dtype = torch.float16

  # Round to 64 for SDXL
  W = round128(args.w)
  H = round128(args.h)

  seed_gen = set_seed(args.seed)

  # Load images
  input_pil_raw = Image.open(args.input).convert("RGB")

  # Resize with reflect-pad (keeps scene geometry)
  input_pil, pad_meta = resize_with_reflect_pad(input_pil_raw, W, H)
  input_pil.save("padded.jpg")

  # Face analysis
  face_app = make_face_app()
  face_packs = extract_face_packs_from_image(face_app, input_pil, device, dtype)

  # Control images
  control_images = prepare_control_images(input_pil, use_lineart_anime=True)

  # Load ControlNets
  controlnets = [
    ControlNetModel.from_pretrained(CONTROLNET_DEPTH, torch_dtype=dtype),
    ControlNetModel.from_pretrained(CONTROLNET_OPENPOSE, torch_dtype=dtype),
    ControlNetModel.from_pretrained(CONTROLNET_LINEART, torch_dtype=dtype, variant="fp16"),
  ]

  # VAE
  vae = AutoencoderKL.from_pretrained(VAE_MODEL, torch_dtype=dtype)  # :contentReference[oaicite:14]{index=14}

  """
  vae = AutoencoderTiny.from_pretrained(
    TINY_VAE_MODEL,
    torch_dtype=dtype,
    use_safetensors=True,
  )  # :contentReference[oaicite:14]{index=14}
  """
  
  # ---------------- Pass 1: SDXL + Multi-ControlNet Img2Img ----------------
  pipe1 = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
    BASE_MODEL,
    controlnet=controlnets,
    vae=vae,
    torch_dtype=dtype,
    use_safetensors=True,
    #variant="fp16" if dtype == torch.float16 else None,
  )

  enable_memory_opts(pipe1)
  torch.cuda.empty_cache()
  pipe1.to(device)

  pipe1.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
    "h94/IP-Adapter",
    subfolder="models/image_encoder",
    torch_dtype=torch.float16
  ).to(device)

  pipe1.scheduler = EulerDiscreteScheduler.from_config(pipe1.scheduler.config)

  cn_scales = [float(x.strip()) for x in args.cn_scales.split(",")]
  if len(cn_scales) != 3:
    raise ValueError("--cn_scales should have format '0.95,1.05,0.85'")

  img = pipe1(
    prompt=args.prompt,
    negative_prompt=args.negative,
    image=input_pil,
    control_image=control_images,
    controlnet_conditioning_scale=cn_scales,
    strength=float(args.strength1),
    guidance_scale=float(args.guidance1),
    num_inference_steps=int(args.steps1),
    generator=seed_gen,
    #ip_adapter_image_embeds=[faceid.id_embeds],
    width=W,
    height=H,
  ).images[0]

  # ---------------- Pass 2: Inpaint refine face ----------------
  if args.do_refine:
    inpaint_pipe = StableDiffusionXLInpaintPipeline.from_pipe(pipe1)
    inpaint_pipe.controlnet = None

    """
    inpaint_pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
      BASE_MODEL,                     # тот же SDXL (Animagine XL 3.1)
      vae=vae,                        # ТОТ ЖЕ VAE, что и в pipe1
      torch_dtype=dtype,
      use_safetensors=True,
    ).to(device)
    """

    inpaint_pipe.scheduler = pipe1.scheduler
    enable_memory_opts(inpaint_pipe)

    for fp in face_packs:
      print("Apply face correction for " + str(list(fp.bbox_xyxy)) + ": step #1", flush=True)
      mask = build_face_mask(
        (W, H),
        fp.bbox_xyxy,
        expand=args.mask_expand,
        blur=args.mask_blur,
      )

      # create/load inpaint pipe once outside loop (лучше)
      apply_faceid_plusv2_to_pipe(
        inpaint_pipe,
        fp,
        device,
        dtype,
        faceid_scale=args.faceid_scale,
        shortcut_scale=args.clip_shortcut_scale,
      )

      img = inpaint_pipe(
        prompt=(
          args.prompt + ", perfect face likeness, same person, correct face proportions" +
          ", balanced face, natural head shape"
        ),
        negative_prompt=(
          args.negative + ", deformed face, distorted head, wide face, big jaw" +
          ", long face, bad face proportions" +
          ", extra eye, double eye, duplicate eye, two pupils, extra pupil, malformed eyes, crossed eyes"
        ),
        image=img,
        mask_image=mask,
        strength=args.strength2,
        guidance_scale=5.0,
        num_inference_steps=22,
        ip_adapter_image_embeds=[fp.id_embeds],  # <-- важно: embeds именно для этого лица
      ).images[0]

      print("Apply face correction for " + str(list(fp.bbox_xyxy)) + ": step #2", flush=True)
      inpaint_pipe.set_ip_adapter_scale(0.0)
      layer = inpaint_pipe.unet.encoder_hid_proj.image_projection_layers[0]
      layer.shortcut = False
      if hasattr(layer, "shortcut_scale"):
        layer.shortcut_scale = 0.0

      zero_id_embeds = torch.zeros_like(face_packs[0].id_embeds)
      img = inpaint_pipe(
        prompt=(
          args.prompt + ", perfect face likeness, same person, correct face proportions" +
          ", balanced face, natural head shape"
        ),
        negative_prompt=(
          args.negative + ", deformed face, distorted head, wide face, big jaw" +
          ", long face, bad face proportions" +
          ", extra eye, double eye, duplicate eye, two pupils, extra pupil, malformed eyes, crossed eyes"
        ),
        image=img,
        mask_image=mask,
        strength=0.12,
        guidance_scale=5.0,
        num_inference_steps=22,
        ip_adapter_image_embeds=[zero_id_embeds],  # <-- важно: embeds именно для этого лица
      ).images[0]

  # Save
  os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
  img = undo_reflect_pad_and_resize(img, pad_meta)
  img.save(args.out)
  print("Saved:", args.out)

  """
  if args.save_debug:
    base, ext = os.path.splitext(args.out)
    control_images[0].save(base + "_depth.png")
    control_images[1].save(base + "_pose.png")
    control_images[2].save(base + "_lineart.png")
    img1.save(base + "_pass1.png")
    if args.do_refine:
      # try to rebuild scene mask for debug if possible
      input_bgr = cv2.cvtColor(np.asarray(input_pil), cv2.COLOR_RGB2BGR)
      faces_scene = face_app.get(input_bgr)
      if faces_scene:
        faces_scene = sorted(
          faces_scene,
          key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),
          reverse=True
        )
        bbox_scene = tuple(int(v) for v in faces_scene[0].bbox)
        mask_dbg = build_face_mask(
          (W, H),
          bbox_scene,
          expand=float(args.mask_expand),
          blur=int(args.mask_blur)
        )
        mask_dbg.save(base + "_mask.png")
  """

if __name__ == "__main__":
  main()
