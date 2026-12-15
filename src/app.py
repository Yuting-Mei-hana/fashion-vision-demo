# -*- coding: utf-8 -*-
"""
Gradio 交互式演示页面
启动后在浏览器上传任意时尚图片，实时输出 Faster R-CNN 检测框与
DeepLabV3 人物分割掩码的叠加结果，可拖动滑块调整置信度阈值。

运行方式：
    python src/app.py
然后浏览器会自动打开本地页面（默认 http://127.0.0.1:7860）。
"""
import os
import tempfile
from pathlib import Path

# 关闭 Gradio 匿名使用统计，避免启动时联网请求造成卡顿或报错
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import torch
from PIL import Image

from detector import load_detector, detect
from segmenter import load_segmenter, segment
from visualize import overlay_mask, draw_boxes, load_font

# 启动时一次性加载模型，后续所有请求共用，避免重复加载
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DETECTOR, DET_CATEGORIES = load_detector(DEVICE)
SEGMENTER, SEG_CATEGORIES = load_segmenter(DEVICE)
PERSON_INDEX = SEG_CATEGORIES.index("person")
FONT = load_font(18)

# 限制输入图片的最长边，与 examples 预处理口径一致；
# 上传超大分辨率图片时先等比缩小，避免分割模型中间特征图占用过大内存
MAX_SIDE = 1200


def prepare_image(image_path):
    """打开上传图片，必要时等比缩小，保存为临时文件并返回其路径"""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    longest = max(width, height)
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = image.resize(new_size, Image.LANCZOS)
    safe_path = Path(tempfile.gettempdir()) / "fashion_app_input.jpg"
    image.save(safe_path, format="JPEG", quality=92)
    return safe_path


def process(image_path, score_threshold):
    """对上传图片做检测、分割与可视化，返回结果图和检测信息文本"""
    if image_path is None:
        return None, "请先上传一张图片"

    # 先做尺寸保护，防止超大图导致内存暴涨、CPU 长时间满载
    safe_path = prepare_image(image_path)

    boxes, labels, scores = detect(
        DETECTOR, safe_path, DEVICE, score_threshold=score_threshold
    )
    mask = segment(SEGMENTER, safe_path, DEVICE)

    image = Image.open(safe_path).convert("RGB")
    image = overlay_mask(image, mask, PERSON_INDEX)
    image = draw_boxes(image, boxes, labels, scores, DET_CATEGORIES, FONT)

    lines = [f"置信度阈值 {score_threshold:.2f}，共检测到 {len(boxes)} 个目标："]
    if len(boxes) == 0:
        lines.append("  （当前阈值下没有保留目标，可尝试调低阈值）")
    for label, score in zip(labels, scores):
        lines.append(f"  · {DET_CATEGORIES[label]}：{score:.3f}")

    return image.convert("RGB"), "\n".join(lines)


def build_demo():
    with gr.Blocks(theme=gr.themes.Soft(), title="时尚图像服装检测与解析演示") as demo:
        gr.Markdown(
            "# 基于预训练模型的时尚图像服装检测与解析演示系统\n"
            "左侧上传图片并调整置信度阈值，右侧实时显示检测框与人物分割结果。"
        )
        with gr.Row():
            with gr.Column():
                input_file = gr.File(
                    file_types=[".jpg", ".jpeg", ".png", ".bmp", ".webp"],
                    label="输入时尚图片",
                )
                input_preview = gr.Image(
                    label="原图预览", type="filepath", interactive=False
                )
                threshold = gr.Slider(
                    minimum=0.1, maximum=0.95, value=0.7, step=0.05,
                    label="检测置信度阈值",
                )
                submit = gr.Button("开始检测", variant="primary")
            with gr.Column():
                output_image = gr.Image(type="pil", label="检测与分割结果")
                info = gr.Textbox(label="检测信息", lines=8)

        submit.click(
            fn=process,
            inputs=[input_file, threshold],
            outputs=[output_image, info],
        )
        threshold.change(
            fn=process,
            inputs=[input_file, threshold],
            outputs=[output_image, info],
        )
        # 选好文件后，在只读预览区显示原图（不经过任何裁剪交互）
        input_file.change(
            fn=lambda path: path,
            inputs=input_file,
            outputs=input_preview,
        )
        gr.Markdown(
            "模型：Faster R-CNN（ResNet50-FPN，目标检测）＋ "
            "DeepLabV3（ResNet50，语义分割），均为 torchvision COCO 预训练权重。"
        )
    return demo


if __name__ == "__main__":
    build_demo().launch(inbrowser=True, server_name="127.0.0.1")
