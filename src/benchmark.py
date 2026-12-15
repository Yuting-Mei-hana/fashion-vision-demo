# -*- coding: utf-8 -*-
"""
推理耗时统计（性能评估）
对 examples/ 下每张图分别统计 Faster R-CNN 检测与 DeepLabV3 分割的端到端耗时，
多次运行取平均，输出控制台表格并生成性能对比图 results/benchmark.png。
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detector import load_detector, detect
from segmenter import load_segmenter, segment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PROJECT_ROOT / "examples"
RESULTS_DIR = PROJECT_ROOT / "results"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 每张图重复推理次数，取平均以减小偶然波动
RUNS = 3
# 固定使用前面实验确定的检测阈值
SCORE_THRESHOLD = 0.7

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def average_time(fn, runs=RUNS):
    """重复执行 fn，返回平均耗时（秒）"""
    records = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        records.append(time.perf_counter() - start)
    return sum(records) / len(records)


def main():
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    print(f"使用设备：{device}，每张图重复 {RUNS} 次取平均\n")

    detector, _ = load_detector(device)
    segmenter, seg_categories = load_segmenter(device)

    image_paths = [
        p for p in sorted(EXAMPLES_DIR.iterdir())
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_paths:
        print("examples/ 目录下没有找到图片")
        return

    # 预热：第一次推理包含额外的初始化开销，先跑一次但不计入统计
    first = image_paths[0]
    detect(detector, first, device, score_threshold=SCORE_THRESHOLD)
    segment(segmenter, first, device)

    names, det_times, seg_times, obj_counts = [], [], [], []
    for image_path in image_paths:
        det_seconds = average_time(
            lambda: detect(detector, image_path, device,
                           score_threshold=SCORE_THRESHOLD)
        )
        seg_seconds = average_time(
            lambda: segment(segmenter, image_path, device)
        )
        boxes, _, _ = detect(detector, image_path, device,
                             score_threshold=SCORE_THRESHOLD)

        names.append(image_path.name)
        det_times.append(det_seconds)
        seg_times.append(seg_seconds)
        obj_counts.append(len(boxes))
        print(f"{image_path.name}：检测 {det_seconds:.3f}s | "
              f"分割 {seg_seconds:.3f}s | 单图合计 "
              f"{det_seconds + seg_seconds:.3f}s | 检出目标 {len(boxes)} 个")

    avg_det = sum(det_times) / len(det_times)
    avg_seg = sum(seg_times) / len(seg_times)
    print("\n===== 平均耗时 =====")
    print(f"Faster R-CNN 检测：{avg_det:.3f}s/张")
    print(f"DeepLabV3 分割  ：{avg_seg:.3f}s/张")
    print(f"单图平均总耗时  ：{avg_det + avg_seg:.3f}s")

    # 生成分组柱状图
    import numpy as np
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=200)
    bar1 = ax.bar(x - width / 2, det_times, width,
                  label="Faster R-CNN 检测", color="#9DB89B", edgecolor="#555555")
    bar2 = ax.bar(x + width / 2, seg_times, width,
                  label="DeepLabV3 分割", color="#8FA9B8", edgecolor="#555555")
    for bars in (bar1, bar2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"图{i+1}" for i in range(len(names))], fontsize=12)
    ax.set_ylabel("单图平均耗时 / 秒", fontsize=12)
    ax.set_title(f"两个预训练模型的推理耗时对比（{device}，{RUNS} 次平均）",
                 fontsize=14)
    ax.legend(fontsize=11)
    ax.set_ylim(0, max(det_times + seg_times) * 1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    RESULTS_DIR.mkdir(exist_ok=True)
    output = RESULTS_DIR / "benchmark.png"
    plt.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\n性能对比图已保存：{output}")


if __name__ == "__main__":
    main()
