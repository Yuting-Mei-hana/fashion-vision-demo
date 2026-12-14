# -*- coding: utf-8 -*-
"""
程序入口
批量处理 examples/ 目录下的所有时尚图片，结果保存到 results/
"""
from pathlib import Path

import torch
from PIL import Image

from detector import load_detector, detect
from segmenter import load_segmenter, segment
from visualize import overlay_mask, draw_boxes, load_font

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PROJECT_ROOT / "examples"
RESULTS_DIR = PROJECT_ROOT / "results"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备：{device}")

    # 两个模型只加载一次，所有图片共用，避免重复加载
    detector, det_categories = load_detector(device)
    segmenter, seg_categories = load_segmenter(device)
    person_index = seg_categories.index("person")
    font = load_font()

    image_paths = [
        p for p in sorted(EXAMPLES_DIR.iterdir())
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_paths:
        print("examples/ 目录下没有找到图片")
        return

    print(f"共发现 {len(image_paths)} 张图片，开始处理...")
    for index, image_path in enumerate(image_paths, start=1):
        boxes, labels, scores = detect(
            detector, image_path, device, score_threshold=0.7
        )
        mask = segment(segmenter, image_path, device)

        image = Image.open(image_path).convert("RGB")
        image = overlay_mask(image, mask, person_index)
        image = draw_boxes(image, boxes, labels, scores, det_categories, font)

        output_path = RESULTS_DIR / f"{image_path.stem}_result.jpg"
        image.convert("RGB").save(output_path)
        print(f"[{index}/{len(image_paths)}] {image_path.name} -> {output_path.name}")

    print("全部处理完成，结果保存在 results/ 目录")


if __name__ == "__main__":
    main()
