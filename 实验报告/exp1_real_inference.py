"""
实验一：ResNet34 COVID-19 肺炎分类 — 真实结果图生成
=====================================================
基于测试集真实推理结果，生成四张科研规范图表：
  1. confusion_matrix_real.png   — 混淆矩阵热力图
  2. per_class_metrics_real.png  — 各类 Precision / Recall / F1 柱状图
  3. prediction_samples.png      — 8 张测试集预测结果展示
  4. classification_report.txt   — 纯文本分类报告
"""
import os
import json
import warnings

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_recall_fscore_support,
)

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ══════════════════════════════════════════════════════════════
# 全局配置
# ══════════════════════════════════════════════════════════════
WEIGHTS_PATH = r"E:\医学系统设计\resnet\resnet34_covid.pth"
JSON_PATH    = r"E:\医学系统设计\resnet\class_indices_covid.json"
TEST_ROOT    = r"E:\医学系统设计\数据集\COVID-19_Radiography_Database\split\test"
OUTPUT_DIR   = r"E:\医学系统设计\实训111\实验报告\exp1_ResNet"
BATCH_SIZE   = 32

# Okabe-Ito 配色（科研绘图）
OKABE_ITO = ['#000000', '#E69F00', '#56B4E9', '#009E73',
             '#F0E442', '#0072B2', '#D55E00', '#CC79A7']

# 科研绘图规范
mpl.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "SimSun", "serif"],
    "font.size":        10,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "axes.spines.top":  True,
    "axes.spines.right": True,
    "axes.grid":        True,
    "axes.axisbelow":   True,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "figure.dpi":       150,
})

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════
def load_model(device):
    """加载 ResNet34 并载入 COVID-19 训练权重"""
    model = models.resnet34(weights=None)
    in_features = model.fc.in_features          # 512
    model.fc = nn.Linear(in_features, 3)
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def get_class_names():
    """从 JSON 映射文件获取类名（按 index 排序）"""
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        # mapping: {"0": "COVID", "1": "NORMAL", "2": "Viral Pneumonia"}
        names = [mapping[str(i)] for i in range(len(mapping))]
    else:
        names = sorted(os.listdir(TEST_ROOT))
    return names


def run_inference(model, device, class_names):
    """在测试集上跑推理，返回 (all_labels, all_preds, all_probs, all_paths)"""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    test_dataset = datasets.ImageFolder(root=TEST_ROOT, transform=transform)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    )
    print(f"测试集共 {len(test_dataset)} 张图片，类别：{class_names}")

    all_labels, all_preds, all_probs, all_paths = [], [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs  = torch.softmax(outputs, dim=1)
            preds  = torch.argmax(probs, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 获取文件路径（用于 prediction_samples）
    all_paths = [s[0] for s in test_dataset.samples]

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)

    acc = (all_labels == all_preds).mean()
    print(f"测试准确率: {acc:.4f} ({acc*100:.2f}%)")
    print(classification_report(all_labels, all_preds,
                                target_names=class_names, digits=4))
    return all_labels, all_preds, all_probs, all_paths, acc


# ══════════════════════════════════════════════════════════════
# 图 1 — 混淆矩阵
# ══════════════════════════════════════════════════════════════
def plot_confusion_matrix(all_labels, all_preds, class_names, acc):
    cm = confusion_matrix(all_labels, all_preds)
    n_cls = len(class_names)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")

    ax.set_xticks(range(n_cls))
    ax.set_yticks(range(n_cls))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix — ResNet34 COVID-19\n"
                 f"Overall Accuracy = {acc:.2%}", fontsize=12)

    # 数值标注
    thresh = cm.max() / 2.0
    for i in range(n_cls):
        for j in range(n_cls):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    fontsize=14, fontweight="bold", color=color)

    # 颜色条
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Count", fontsize=10)

    # 行归一化标注在右侧
    row_sums = cm.sum(axis=1, keepdims=True)
    row_acc = cm.diagonal() / row_sums.flatten()
    for i in range(n_cls):
        ax.text(n_cls - 0.3, i,
                f"{row_acc[i]:.1%}",
                ha="left", va="center", fontsize=8,
                color="#555555", style="italic",
                transform=ax.transData)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrix_real.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path}")


# ══════════════════════════════════════════════════════════════
# 图 2 — Per-class Precision / Recall / F1
# ══════════════════════════════════════════════════════════════
def plot_per_class_metrics(all_labels, all_preds, class_names):
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=range(len(class_names)),
    )
    n_cls = len(class_names)
    x = np.arange(n_cls)
    width = 0.25
    metrics = [precision, recall, f1]
    labels_m = ["Precision", "Recall", "F1-Score"]
    colors = ["#0072B2", "#E69F00", "#009E73"]   # Okabe-Ito 前三色

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars_groups = []
    for i, (vals, lbl, c) in enumerate(zip(metrics, labels_m, colors)):
        bars = ax.bar(x + i * width, vals, width, label=lbl, color=c,
                      edgecolor="white", linewidth=0.5)
        bars_groups.append(bars)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.18)
    ax.set_title("Per-Class Classification Metrics — ResNet34 COVID-19",
                 fontsize=12)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    # 右侧标注样本数
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    for i, s in enumerate(support):
        ax2.text(i + width, -0.02, f"n={s}",
                 ha="center", va="top", fontsize=7, color="#888888",
                 transform=ax2.get_xaxis_transform())
    ax2.set_yticks([])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "per_class_metrics_real.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path}")


# ══════════════════════════════════════════════════════════════
# 图 3 — 8 张预测样本展示
# ══════════════════════════════════════════════════════════════
def plot_prediction_samples(all_labels, all_preds, all_probs,
                            all_paths, class_names):
    from PIL import Image

    inv_normalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
    )

    # 策略：每类各取若干，混合正确/错误
    np.random.seed(42)
    n_sample = 8
    indices = np.random.choice(len(all_labels), size=n_sample, replace=False)
    # 确保至少包含一个错误预测（如果存在）
    wrong_idx = np.where(all_labels != all_preds)[0]
    if len(wrong_idx) > 0 and not any(i in wrong_idx for i in indices):
        indices[-1] = wrong_idx[0]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for k, idx in enumerate(indices):
        row, col = divmod(k, 4)
        ax = axes[row][col]

        img = Image.open(all_paths[idx]).convert("RGB")
        img = img.resize((224, 224))
        ax.imshow(img)

        true_cls = class_names[all_labels[idx]]
        pred_cls = class_names[all_preds[idx]]
        conf     = all_probs[idx][all_preds[idx]]
        correct  = all_labels[idx] == all_preds[idx]

        title_color = "#009E73" if correct else "#D55E00"
        mark = "✓" if correct else "✗"
        ax.set_title(f"{mark} {pred_cls} ({conf:.2f})\nTrue: {true_cls}",
                     fontsize=8, color=title_color, fontweight="bold",
                     pad=4)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Prediction Samples — ResNet34 COVID-19",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "prediction_samples.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path}")


# ══════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════
def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 加载模型
    model = load_model(device)
    class_names = get_class_names()
    print(f"Class names: {class_names}")

    # 推理
    all_labels, all_preds, all_probs, all_paths, acc = run_inference(
        model, device, class_names,
    )

    # 生成四张图
    print("\n--- 生成结果图 ---")
    plot_confusion_matrix(all_labels, all_preds, class_names, acc)
    plot_per_class_metrics(all_labels, all_preds, class_names)
    plot_prediction_samples(all_labels, all_preds, all_probs,
                            all_paths, class_names)

    # 保存分类报告
    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"ResNet34 COVID-19 Pneumonia Classification Report\n")
        f.write(f"{'='*55}\n")
        f.write(f"Test Accuracy: {acc:.4f} ({acc*100:.2f}%)\n")
        f.write(f"Test Samples:  {len(all_labels)}\n")
        f.write(f"Classes:       {class_names}\n\n")
        f.write(classification_report(all_labels, all_preds,
                                      target_names=class_names, digits=4))
        cm = confusion_matrix(all_labels, all_preds)
        f.write(f"\nConfusion Matrix:\n{cm}\n")
    print(f"[saved] {report_path}")

    print(f"\n全部完成！结果保存在: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
