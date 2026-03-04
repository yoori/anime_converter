#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse

from anime_converter.anime_converter import AnimeConverter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Путь к исходному фото (сцена).")
    parser.add_argument("--out", required=True, help="Путь к выходному png/jpg.")

    parser.add_argument("--w", type=int, default=1024)
    parser.add_argument("--h", type=int, default=1024)

    parser.add_argument("--seed", type=int, default=12345)

    parser.add_argument("--steps1", type=int, default=30)
    parser.add_argument("--strength1", type=float, default=0.38)
    parser.add_argument("--guidance1", type=float, default=5.5)
    parser.add_argument("--cn_scales", type=str, default="0.95,1.05,0.85", help="depth,pose,lineart")

    parser.add_argument("--faceid_scale", type=float, default=0.55, help="Сила FaceID (identity).")
    parser.add_argument("--clip_shortcut_scale", type=float, default=1.2, help="Сила shortcut для PlusV2 (структура лица).")

    parser.add_argument("--do_refine", action="store_true", help="Включить 2-й проход inpaint по маске лица.")
    parser.add_argument("--steps2", type=int, default=22)
    parser.add_argument("--strength2", type=float, default=0.28)
    parser.add_argument("--guidance2", type=float, default=5.0)
    parser.add_argument("--mask_expand", type=float, default=1.25)
    parser.add_argument("--mask_blur", type=int, default=8)

    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "anime style, high quality, clean lineart, detailed face, "
            "same pose, same composition, same clothing, same background"
        ),
    )
    parser.add_argument(
        "--negative",
        type=str,
        default=(
            "lowres, blurry, bad anatomy, extra limbs, different pose, "
            "different clothes, different background, watermark, text"
        ),
    )

    parser.add_argument("--save_debug", action="store_true", help="Сохранить depth/pose/line/mask рядом с out.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    converter = AnimeConverter()
    converter.convert(args)


if __name__ == "__main__":
    main()
