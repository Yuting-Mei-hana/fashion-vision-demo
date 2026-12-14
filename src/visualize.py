# -*- coding: utf-8 -*-
"""
可视化模块
将检测框、类别标签和分割掩码叠加到原图上，生成结果图片
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from detector import load_detector, detect
from segmenter import load_segmenter, segment

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 半透明分割掩码颜色（浅蓝）
MASK_COLOR = (100, 160, 230, 95)
# 检测框与标签底色（红）
BOX_COLOR = (234, 88, 88)


def load_font(size=16):
    """加载 TrueType 字体，失败时回退到默认字体"""
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def overlay_mask(image, mask, person_index):
    """在原图上叠加 person 类别的半透明掩码"""
    binary = (mask == person_index).numpy().astype("uint8") * 255
    mask_layer = Image.fromarray(binary)
    colored = Image.new("RGBA", image.size, MASK_COLOR)
    transparent = Image.new("RGBA", image.size, (0, 0, 0, 0))
    # 掩码为 255 的位置显示彩色，其余保持透明
    overlay = Image.composite(colored, transparent, mask_layer)
    return Image.alpha_composite(image.convert("RGBA"), overlay)


def draw_boxes(image, boxes, labels, scores, categories, font):
    """绘制检测框和类别标签"""
    draw = ImageDraw.Draw(image)
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=3)
        text = f"{categories[label]} {score:.2f}"
        text_bbox = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle(text_bbox, fill=BOX_COLOR)
        draw.text((x1, y1), text, fill=(255, 255, 255), font=font)
    return image


def visualize(image_path, output_path, device="cpu"):
    detector, det_categories = load_detector(device)
    segmenter, seg_categories = load_segmenter(device)

    # 检测阈值固定为前面实验确定的 0.7
    boxes, labels, scores = detect(detector, image_path, device, score_threshold=0.7)
    mask = segment(segmenter, image_path, device)

    image = Image.open(image_path).convert("RGB")
    person_index = seg_categories.index("person")
    image = overlay_mask(image, mask, person_index)
    image = draw_boxes(image, boxes, labels, scores, det_categories, load_font())

    image.convert("RGB").save(output_path)
    print(f"结果已保存：{output_path}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_path = PROJECT_ROOT / "examples" / "01.jpg"
    output_path = PROJECT_ROOT / "results" / "01_result.jpg"
    visualize(input_path, output_path, device)
