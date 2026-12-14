# -*- coding: utf-8 -*-
"""
语义分割模块
加载 COCO 预训练的 DeepLabV3（ResNet50），对图片进行像素级语义分割
"""
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    DeepLabV3_ResNet50_Weights,
)
from torchvision.transforms.functional import to_tensor, normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ImageNet 标准化参数，与模型训练时保持一致
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_segmenter(device="cpu"):
    """加载 DeepLabV3 预训练模型，返回模型和类别名称表"""
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights)
    model.to(device)
    model.eval()
    return model, weights.meta["categories"]


def segment(model, image_path, device="cpu"):
    """对单张图片做语义分割，返回与原图同尺寸的类别索引掩码"""
    image = Image.open(image_path).convert("RGB")
    image_tensor = to_tensor(image)
    image_tensor = normalize(image_tensor, mean=MEAN, std=STD)
    with torch.no_grad():
        output = model(image_tensor.unsqueeze(0).to(device))
    # 在类别通道上取最大值，得到每个像素的类别索引，形状 [H, W]
    mask = output["out"].argmax(dim=1).squeeze(0).cpu()
    return mask


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备：{device}")
    model, categories = load_segmenter(device)

    image_path = PROJECT_ROOT / "examples" / "01.jpg"
    mask = segment(model, image_path, device)

    print(f"图片：{image_path.name}，掩码尺寸 {mask.shape}，候选类别 {len(categories)} 个")
    print("各类别像素占比：")
    total_pixels = mask.numel()
    for class_id, count in zip(*mask.unique(return_counts=True)):
        name = categories[class_id]
        ratio = count.item() / total_pixels * 100
        print(f"  {name:<12} {count.item():>8} 像素  {ratio:5.1f}%")
