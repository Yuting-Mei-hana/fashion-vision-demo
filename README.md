# 基于预训练模型的时尚图像服装检测与解析演示系统

本项目直接调用 torchvision 提供的两个预训练模型，对时尚图片进行目标检测与语义分割，并将检测框和服装分割掩码叠加可视化，构成一个可演示的图像解析系统，无需自行训练模型。

## 功能

- 使用 Faster R-CNN（ResNet50-FPN，COCO 预训练）对图像进行目标检测，输出检测框与类别标签
- 使用 DeepLabV3（ResNet50，COCO 预训练）对图像进行语义分割，输出分割掩码
- 将检测框与分割掩码叠加在原图上，保存为结果图片
- 支持对 `examples/` 目录下的多张图片批量处理

## 目录结构

```
fashion-vision-demo/
├── README.md            # 项目说明
├── requirements.txt     # 运行依赖
├── .gitignore
├── examples/            # 输入的测试图片
├── results/             # 输出的结果图片
└── src/                 # 源代码
    ├── detector.py      # 目标检测模块
    ├── segmenter.py     # 语义分割模块
    ├── visualize.py     # 结果叠加可视化
    └── main.py          # 程序入口，批量处理
```

## 运行环境

- Python 3.9+
- 依赖见 `requirements.txt`，CPU 版本 PyTorch 即可运行

## 安装步骤

```bash
# 建议在虚拟环境中安装
pip install -r requirements.txt
```

首次运行时，程序会自动从 download.pytorch.org 下载两个预训练权重（各约 160MB），并缓存到用户目录下的 `.cache/torch/hub/checkpoints/`，之后运行无需重复下载。

## 使用方法

将测试图片放入 `examples/` 目录，然后运行：

```bash
python src/main.py
```

处理结果将保存到 `results/` 目录。

## 结果展示

<!-- 结果截图将在程序跑通后补充 -->
