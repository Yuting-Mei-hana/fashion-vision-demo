# -*- coding: utf-8 -*-
"""
Gradio 交互式演示页面
启动后在浏览器上传任意时尚图片，实时输出 Faster R-CNN 检测框与
DeepLabV3 人物分割掩码的叠加结果，可拖动滑块调整置信度阈值。

运行方式：
    python src/app.py
然后浏览器会自动打开本地页面（默认 http://127.0.0.1:7860）。
"""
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


def process(image_path, score_threshold):
    """对上传图片做检测、分割与可视化，返回结果图和检测信息文本"""
    if image_path is None:
        return None, "请先上传一张图片"

    boxes, labels, scores = detect(
        DETECTOR, image_path, DEVICE, score_threshold=score_threshold
    )
    mask = segment(SEGMENTER, image_path, DEVICE)

    image = Image.open(image_path).convert("RGB")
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
                input_image = gr.Image(type="filepath", label="输入时尚图片")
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
            inputs=[input_image, threshold],
            outputs=[output_image, info],
        )
        threshold.change(
            fn=process,
            inputs=[input_image, threshold],
            outputs=[output_image, info],
        )
        gr.Markdown(
            "模型：Faster R-CNN（ResNet50-FPN，目标检测）＋ "
            "DeepLabV3（ResNet50，语义分割），均为 torchvision COCO 预训练权重。"
        )
    return demo


if __name__ == "__main__":
    build_demo().launch(inbrowser=True, server_name="127.0.0.1")
