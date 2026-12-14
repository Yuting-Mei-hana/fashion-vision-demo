# -*- coding: utf-8 -*-
"""
目标检测模块
加载 COCO 预训练的 Faster R-CNN（ResNet50-FPN），对图片进行目标检测
"""
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.transforms.functional import to_tensor

# 项目根目录（src 的上一级），用于定位 examples 文件夹
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_detector(device="cpu"):
    """加载 Faster R-CNN 预训练模型，返回模型和类别名称表"""
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights)
    model.to(device)
    model.eval()  # 评估模式：关闭 dropout，冻结批归一化统计量
    # 类别名称直接从权重元数据读取，顺序与模型输出的 label 索引对应
    return model, weights.meta["categories"]


def detect(model, image_path, device="cpu", score_threshold=0.5):
    """检测单张图片，返回超过置信度阈值的边界框、类别索引和置信度"""
    image = Image.open(image_path).convert("RGB")
    image_tensor = to_tensor(image).to(device)  # 转为张量并归一化到 0~1
    with torch.no_grad():  # 推理不计算梯度，节省内存
        outputs = model([image_tensor])
    result = outputs[0]
    boxes = result["boxes"].cpu()
    labels = result["labels"].cpu()
    scores = result["scores"].cpu()
    keep = scores >= score_threshold  # 过滤掉低置信度的检测结果
    return boxes[keep], labels[keep], scores[keep]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备：{device}")
    model, categories = load_detector(device)

    image_path = PROJECT_ROOT / "examples" / "01.jpg"

    # 用不同置信度阈值分别检测，观察阈值对结果的影响
    for threshold in [0.5, 0.7, 0.95]:
        boxes, labels, scores = detect(
            model, image_path, device, score_threshold=threshold
        )
        print(f"\n阈值 {threshold}：保留 {len(boxes)} 个目标")
        for box, label, score in zip(boxes, labels, scores):
            x1, y1, x2, y2 = [round(v, 1) for v in box.tolist()]
            print(f"  {categories[label]:<12} 置信度 {score:.3f}  框 [{x1}, {y1}, {x2}, {y2}]")
