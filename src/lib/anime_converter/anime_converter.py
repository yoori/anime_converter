#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import os
import typing
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from controlnet_aux import MidasDetector, OpenposeDetector
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    EulerDiscreteScheduler,
    StableDiffusionXLControlNetImg2ImgPipeline,
    StableDiffusionXLInpaintPipeline,
)
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from transformers import CLIPVisionModelWithProjection


# lineart detectors can differ by version
try:
    from controlnet_aux import LineartAnimeDetector  # type: ignore

    _HAS_LINEART_ANIME = True
except Exception:
    _HAS_LINEART_ANIME = False
    from controlnet_aux import LineartDetector  # type: ignore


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


@dataclass
class FaceIDPack:
    id_embeds: torch.Tensor  # (2,1,1,512) for ip_adapter_image_embeds
    clip_face_224: Image.Image
    bbox_xyxy: typing.Tuple[int, int, int, int]


class AnimeConverter:
    BASE_MODEL = "cagliostrolab/animagine-xl-3.1"
    VAE_MODEL = "madebyollin/sdxl-vae-fp16-fix"

    CONTROLNET_DEPTH = "diffusers/controlnet-depth-sdxl-1.0"
    CONTROLNET_OPENPOSE = "xinsir/controlnet-openpose-sdxl-1.0"
    CONTROLNET_LINEART = "r3gm/controlnet-lineart-anime-sdxl-fp16"

    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.float16):
        self.device = torch.device(device)
        self.dtype = dtype

    def set_seed(self, seed: int) -> torch.Generator:
        generator = torch.Generator(device=str(self.device))
        generator.manual_seed(seed)
        return generator

    @staticmethod
    def round128(value: int) -> int:
        return int(math.ceil(value / 128.0) * 128)

    @staticmethod
    def resize_with_reflect_pad(
        img: Image.Image,
        target_w: int,
        target_h: int,
    ) -> typing.Tuple[Image.Image, PadMeta]:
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

        return padded, PadMeta(
            orig_w=orig_w,
            orig_h=orig_h,
            target_w=target_w,
            target_h=target_h,
            new_w=new_w,
            new_h=new_h,
            left=left,
            top=top,
        )

    @staticmethod
    def undo_reflect_pad_and_resize(img: Image.Image, meta: PadMeta) -> Image.Image:
        cropped = img.crop((meta.left, meta.top, meta.left + meta.new_w, meta.top + meta.new_h))
        return cropped.resize((meta.orig_w, meta.orig_h), Image.LANCZOS)

    @staticmethod
    def make_face_app() -> FaceAnalysis:
        app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        return app

    @staticmethod
    def _bbox_area(bbox: typing.Sequence[float]) -> float:
        return max(0, (bbox[2] - bbox[0])) * max(0, (bbox[3] - bbox[1]))

    def extract_face_packs_from_image(
        self,
        face_app: FaceAnalysis,
        img_pil: Image.Image,
        max_faces: int = 10,
    ) -> typing.List[FaceIDPack]:
        bgr = cv2.cvtColor(np.asarray(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        faces = face_app.get(bgr)
        if not faces:
            return []

        faces = sorted(faces, key=lambda face: self._bbox_area(face.bbox), reverse=True)[:max_faces]

        packs: typing.List[FaceIDPack] = []
        for face in faces:
            x0, y0, x1, y1 = [int(v) for v in face.bbox]

            emb = torch.from_numpy(face.normed_embedding).float()
            pos = emb[None, None, None, :]
            neg = torch.zeros_like(pos)
            id_embeds = torch.cat([neg, pos], dim=0).to(device=self.device, dtype=self.dtype)

            aligned_bgr = face_align.norm_crop(bgr, landmark=face.kps, image_size=224)
            aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
            clip_face_224 = Image.fromarray(aligned_rgb, mode="RGB")

            packs.append(
                FaceIDPack(
                    id_embeds=id_embeds,
                    clip_face_224=clip_face_224,
                    bbox_xyxy=(x0, y0, x1, y1),
                )
            )

        return packs

    @staticmethod
    def build_face_mask(
        size_wh: typing.Tuple[int, int],
        bbox_xyxy: typing.Tuple[int, int, int, int],
        expand: float = 1.6,
        blur: int = 12,
    ) -> Image.Image:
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

    @staticmethod
    def prepare_control_images(
        init_img: Image.Image,
        use_lineart_anime: bool = True,
    ) -> typing.List[Image.Image]:
        midas = MidasDetector.from_pretrained("lllyasviel/Annotators")
        openpose = OpenposeDetector.from_pretrained("lllyasviel/Annotators")

        depth = midas(init_img).convert("RGB")
        pose = openpose(init_img).convert("RGB")

        if use_lineart_anime and _HAS_LINEART_ANIME:
            line = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators")(init_img).convert("RGB")
        else:
            line = LineartDetector.from_pretrained("lllyasviel/Annotators")(init_img).convert("RGB")

        return [depth, pose, line]

    @staticmethod
    def enable_memory_opts(pipe) -> None:
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        pipe.enable_vae_tiling()
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

    @staticmethod
    def ensure_image_encoder(pipe, device, dtype) -> None:
        if getattr(pipe, "image_encoder", None) is not None:
            return

        pipe.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "openai/clip-vit-large-patch14",
            torch_dtype=dtype,
        ).to(device)
        pipe.image_encoder.eval()

    def apply_faceid_plusv2_to_pipe(
        self,
        pipe,
        face_pack: FaceIDPack,
        faceid_scale: float = 0.85,
        shortcut_scale: float = 2.0,
    ) -> None:
        self.ensure_image_encoder(pipe, self.device, self.dtype)

        pipe.load_ip_adapter(
            "h94/IP-Adapter-FaceID",
            weight_name="ip-adapter-faceid-plusv2_sdxl.bin",
            subfolder="",
        )
        pipe.set_ip_adapter_scale(faceid_scale)

        face_224 = face_pack.clip_face_224.convert("RGB").resize((224, 224), Image.BICUBIC)
        clip_embeds = pipe.prepare_ip_adapter_image_embeds(
            ip_adapter_image=[face_224],
            ip_adapter_image_embeds=None,
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
        )[0]

        layer = pipe.unet.encoder_hid_proj.image_projection_layers[0]
        layer.clip_embeds = clip_embeds.to(dtype=self.dtype)
        layer.shortcut = True
        if hasattr(layer, "shortcut_scale"):
            layer.shortcut_scale = float(shortcut_scale)

    def convert(self, args) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA не доступна. Нужна NVIDIA GPU.")

        width = self.round128(args.w)
        height = self.round128(args.h)
        seed_gen = self.set_seed(args.seed)

        input_pil_raw = Image.open(args.input).convert("RGB")
        input_pil, pad_meta = self.resize_with_reflect_pad(input_pil_raw, width, height)
        input_pil.save("padded.jpg")

        face_app = self.make_face_app()
        face_packs = self.extract_face_packs_from_image(face_app, input_pil)
        control_images = self.prepare_control_images(input_pil, use_lineart_anime=True)

        controlnets = [
            ControlNetModel.from_pretrained(self.CONTROLNET_DEPTH, torch_dtype=self.dtype),
            ControlNetModel.from_pretrained(self.CONTROLNET_OPENPOSE, torch_dtype=self.dtype),
            ControlNetModel.from_pretrained(self.CONTROLNET_LINEART, torch_dtype=self.dtype, variant="fp16"),
        ]

        vae = AutoencoderKL.from_pretrained(self.VAE_MODEL, torch_dtype=self.dtype)

        pipe1 = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            self.BASE_MODEL,
            controlnet=controlnets,
            vae=vae,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )

        self.enable_memory_opts(pipe1)
        torch.cuda.empty_cache()
        pipe1.to(self.device)

        pipe1.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter",
            subfolder="models/image_encoder",
            torch_dtype=torch.float16,
        ).to(self.device)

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
            width=width,
            height=height,
        ).images[0]

        if args.do_refine:
            inpaint_pipe = StableDiffusionXLInpaintPipeline.from_pipe(pipe1)
            inpaint_pipe.controlnet = None

            inpaint_pipe.scheduler = pipe1.scheduler
            self.enable_memory_opts(inpaint_pipe)

            for face_pack in face_packs:
                print(f"Apply face correction for {list(face_pack.bbox_xyxy)}: step #1", flush=True)
                mask = self.build_face_mask(
                    (width, height),
                    face_pack.bbox_xyxy,
                    expand=args.mask_expand,
                    blur=args.mask_blur,
                )

                self.apply_faceid_plusv2_to_pipe(
                    inpaint_pipe,
                    face_pack,
                    faceid_scale=args.faceid_scale,
                    shortcut_scale=args.clip_shortcut_scale,
                )

                img = inpaint_pipe(
                    prompt=args.prompt
                    + ", perfect face likeness, same person, correct face proportions"
                    + ", balanced face, natural head shape",
                    negative_prompt=args.negative
                    + ", deformed face, distorted head, wide face, big jaw"
                    + ", long face, bad face proportions"
                    + ", extra eye, double eye, duplicate eye, two pupils, extra pupil, malformed eyes, crossed eyes",
                    image=img,
                    mask_image=mask,
                    strength=args.strength2,
                    guidance_scale=5.0,
                    num_inference_steps=22,
                    ip_adapter_image_embeds=[face_pack.id_embeds],
                ).images[0]

                print(f"Apply face correction for {list(face_pack.bbox_xyxy)}: step #2", flush=True)
                inpaint_pipe.set_ip_adapter_scale(0.0)
                layer = inpaint_pipe.unet.encoder_hid_proj.image_projection_layers[0]
                layer.shortcut = False
                if hasattr(layer, "shortcut_scale"):
                    layer.shortcut_scale = 0.0

                zero_id_embeds = torch.zeros_like(face_packs[0].id_embeds)
                img = inpaint_pipe(
                    prompt=args.prompt
                    + ", perfect face likeness, same person, correct face proportions"
                    + ", balanced face, natural head shape",
                    negative_prompt=args.negative
                    + ", deformed face, distorted head, wide face, big jaw"
                    + ", long face, bad face proportions"
                    + ", extra eye, double eye, duplicate eye, two pupils, extra pupil, malformed eyes, crossed eyes",
                    image=img,
                    mask_image=mask,
                    strength=0.12,
                    guidance_scale=5.0,
                    num_inference_steps=22,
                    ip_adapter_image_embeds=[zero_id_embeds],
                ).images[0]

        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        img = self.undo_reflect_pad_and_resize(img, pad_meta)
        img.save(args.out)
        print("Saved:", args.out)
