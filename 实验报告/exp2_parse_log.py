#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验二 - Faster R-CNN 血细胞检测: 训练日志解析与Loss曲线绘制
从训练日志中提取真实的训练loss数据，绘制Loss曲线和Epoch对比图。
"""

import re
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ============================================================
# 0. 绘图规范
# ============================================================
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "SimSun", "serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "axes.axisbelow": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Okabe-Ito 配色
COLORS = {
    "total":          "#000000",  # 黑色 - total loss
    "classifier":     "#0072B2",  # 蓝
    "box_reg":        "#E69F00",  # 橙
    "objectness":     "#009E73",  # 绿
    "rpn_box_reg":    "#D55E00",  # 红
}

# ============================================================
# 1. 解析训练日志
# ============================================================
LOG_PATH = "E:/医学系统设计/Test6_faster_rcnn/blood_short_train_20260605.log"
OUT_DIR  = "E:/医学系统设计/实训111/实验报告/exp2_FasterRCNN"

# 读取日志 (UTF-16-LE)
with open(LOG_PATH, "rb") as f:
    raw = f.read()
text = raw.decode("utf-16-le")
lines = text.splitlines()

# ---------- 提取训练loss数据 ----------
# 匹配格式: Epoch: [N]  [  X/382]  ... loss: X.XXXX (X.XXXX)  loss_classifier: ...
train_pattern = re.compile(
    r"Epoch:\s*\[(\d+)\]\s+\[\s*(\d+)/(\d+)\]"
    r".*?"
    r"loss:\s*([\d.]+)\s*\(([\d.]+)\)"
    r".*?"
    r"loss_classifier:\s*([\d.]+)\s*\(([\d.]+)\)"
    r".*?"
    r"loss_box_reg:\s*([\d.]+)\s*\(([\d.]+)\)"
    r".*?"
    r"loss_objectness:\s*([\d.]+)\s*\(([\d.]+)\)"
    r".*?"
    r"loss_rpn_box_reg:\s*([\d.]+)\s*\(([\d.]+)\)"
)


# 存储结果
train_data = []   # list of dict: epoch, step, total_steps, loss, loss_cls, loss_box, loss_obj, loss_rpn
epoch_end_loss = {}  # epoch -> final running average losses
epoch_map = []    # list of dict: epoch, AP, AP50, AP75

current_epoch = None
for line in lines:
    # 训练行
    m = train_pattern.search(line)
    if m:
        epoch = int(m.group(1))
        step  = int(m.group(2))
        total = int(m.group(3))
        loss_total  = float(m.group(5))  # running average
        loss_cls    = float(m.group(7))
        loss_box    = float(m.group(9))
        loss_obj    = float(m.group(11))
        loss_rpn    = float(m.group(13))

        # 全局步数 = epoch * total_steps + step
        global_step = epoch * total + step

        train_data.append({
            "epoch": epoch,
            "step": step,
            "total_steps": total,
            "global_step": global_step,
            "loss": loss_total,
            "loss_cls": loss_cls,
            "loss_box": loss_box,
            "loss_obj": loss_obj,
            "loss_rpn": loss_rpn,
        })
        current_epoch = epoch


# 更稳健的方式：按行顺序扫描，遇到训练行记录epoch，遇到AP行记录到当前epoch
eval_results = {}  # epoch -> {AP, AP50, AP75}
current_epoch_for_eval = None

# 严格按行匹配 mAP，确保 area=   all (不是 small/medium/large)
_ap_all_re = re.compile(r"IoU=0\.50:0\.95\s*\|\s*area=\s+all\s*\|")
_ap50_re   = re.compile(r"IoU=0\.50\s+\s*\|\s*area=\s+all\s*\|")
_ap75_re   = re.compile(r"IoU=0\.75\s+\s*\|\s*area=\s+all\s*\|")

for line in lines:
    # 检测epoch开始 (允许行首有空格)
    epoch_match = re.search(r"Epoch:\s*\[(\d+)\]", line)
    if epoch_match:
        current_epoch_for_eval = int(epoch_match.group(1))

    # 检测 mAP - 严格匹配 area=   all (排除 small/medium/large)
    stripped = line.strip()
    if _ap_all_re.search(stripped) and "Average Precision" in stripped:
        val = float(stripped.split("=")[-1].strip())
        if current_epoch_for_eval is not None:
            eval_results.setdefault(current_epoch_for_eval, {})["AP"] = val

    if _ap50_re.search(stripped) and "Average Precision" in stripped:
        val = float(stripped.split("=")[-1].strip())
        if current_epoch_for_eval is not None:
            eval_results.setdefault(current_epoch_for_eval, {})["AP50"] = val

    if _ap75_re.search(stripped) and "Average Precision" in stripped:
        val = float(stripped.split("=")[-1].strip())
        if current_epoch_for_eval is not None:
            eval_results.setdefault(current_epoch_for_eval, {})["AP75"] = val

print("=" * 60)
print("解析结果汇总")
print("=" * 60)
print(f"训练日志总行数: {len(lines)}")
print(f"提取训练数据点: {len(train_data)}")
print()

# 打印各epoch的数据
epochs = sorted(set(d["epoch"] for d in train_data))
for ep in epochs:
    ep_data = [d for d in train_data if d["epoch"] == ep]
    print(f"--- Epoch {ep} ---")
    print(f"  数据点数: {len(ep_data)}")
    if ep_data:
        last = ep_data[-1]
        print(f"  最终步数: {last['step']}/{last['total_steps']}")
        print(f"  最终Total Loss: {last['loss']:.4f}")
        print(f"  最终Classifier: {last['loss_cls']:.4f}")
        print(f"  最终Box Reg:    {last['loss_box']:.4f}")
        print(f"  最终Objectness: {last['loss_obj']:.4f}")
        print(f"  最终RPN Reg:    {last['loss_rpn']:.4f}")
    if ep in eval_results:
        er = eval_results[ep]
        print(f"  mAP@0.50:0.95 = {er.get('AP', 'N/A')}")
        print(f"  AP@0.50       = {er.get('AP50', 'N/A')}")
        print(f"  AP@0.75       = {er.get('AP75', 'N/A')}")
    print()

# ============================================================
# 2. 图1: 训练Loss曲线 (training_loss_real.png)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4.5))

for ep in epochs:
    ep_data = [d for d in train_data if d["epoch"] == ep]
    steps = [d["global_step"] for d in ep_data]
    total_steps = ep_data[0]["total_steps"] if ep_data else 382

    # 绘制 total loss
    ax.plot(steps, [d["loss"] for d in ep_data],
            color=COLORS["total"], linewidth=1.5,
            label="Total Loss" if ep == 0 else None,
            marker="o", markersize=3)

    # 绘制分量
    ax.plot(steps, [d["loss_cls"] for d in ep_data],
            color=COLORS["classifier"], linewidth=1.2, linestyle="--",
            label="loss_classifier" if ep == 0 else None,
            marker="^", markersize=3)
    ax.plot(steps, [d["loss_box"] for d in ep_data],
            color=COLORS["box_reg"], linewidth=1.2, linestyle="--",
            label="loss_box_reg" if ep == 0 else None,
            marker="s", markersize=3)
    ax.plot(steps, [d["loss_obj"] for d in ep_data],
            color=COLORS["objectness"], linewidth=1.2, linestyle="--",
            label="loss_objectness" if ep == 0 else None,
            marker="D", markersize=3)
    ax.plot(steps, [d["loss_rpn"] for d in ep_data],
            color=COLORS["rpn_box_reg"], linewidth=1.2, linestyle="--",
            label="loss_rpn_box_reg" if ep == 0 else None,
            marker="v", markersize=3)

# 绘制epoch分隔线
for ep in range(1, max(epochs) + 1):
    ax.axvline(x=ep * 382, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.text(ep * 382, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 3.2,
            f"Epoch {ep}", ha="center", va="bottom", fontsize=8, color="gray")

ax.set_xlabel("Training Steps")
ax.set_ylabel("Loss (Running Average)")
ax.set_title("Faster R-CNN Training Loss Curve (Blood Cell Detection)")
ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
ax.set_ylim(bottom=0)

# x轴标记epoch边界
ep_boundaries = [0] + [ep * 382 for ep in range(1, max(epochs) + 1)] + [(max(epochs) + 1) * 382]
ep_labels = [f"Ep{ep}" for ep in range(max(epochs) + 1)] + [""]
ax2 = ax.twiny()
ax2.set_xlim(ax.get_xlim())
ax2.set_xticks(ep_boundaries)
ax2.set_xticklabels(ep_labels, fontsize=8, color="gray")
ax2.tick_params(axis="x", length=0)

plt.tight_layout()
out1 = os.path.join(OUT_DIR, "training_loss_real.png")
fig.savefig(out1, dpi=300, bbox_inches="tight")
print(f"已保存: {out1}")
plt.close()

# ============================================================
# 3. 图2: 每个Epoch末尾Loss对比 (loss_by_epoch.png)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4.5))

# 提取每个epoch最后一个数据点
epoch_final = {}
for ep in epochs:
    ep_data = [d for d in train_data if d["epoch"] == ep]
    if ep_data:
        epoch_final[ep] = ep_data[-1]

ep_labels_bar = [f"Epoch {ep}" for ep in epochs]
x = np.arange(len(epochs))
width = 0.15

loss_keys = [
    ("loss",     "Total Loss",      COLORS["total"]),
    ("loss_cls", "Classifier",      COLORS["classifier"]),
    ("loss_box", "Box Reg",         COLORS["box_reg"]),
    ("loss_obj", "Objectness",      COLORS["objectness"]),
    ("loss_rpn", "RPN Box Reg",     COLORS["rpn_box_reg"]),
]

for i, (key, label, color) in enumerate(loss_keys):
    vals = [epoch_final[ep][key] for ep in epochs]
    bars = ax.bar(x + i * width - 2 * width, vals, width,
                  label=label, color=color, edgecolor="white", linewidth=0.5)
    # 在柱子上标注数值
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=0)

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss (Running Average)")
ax.set_title("Faster R-CNN Loss by Epoch (End-of-Epoch Values)")
ax.set_xticks(x)
ax.set_xticklabels(ep_labels_bar)
ax.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.9)
ax.set_ylim(bottom=0)

plt.tight_layout()
out2 = os.path.join(OUT_DIR, "loss_by_epoch.png")
fig.savefig(out2, dpi=300, bbox_inches="tight")
print(f"已保存: {out2}")
plt.close()

# ============================================================
# 4. 打印评估结果汇总 (供实验报告引用)
# ============================================================
print()
print("=" * 60)
print("评估结果汇总 (mAP)")
print("=" * 60)
print(f"{'Epoch':<8} {'mAP@0.5:0.95':<16} {'AP@0.50':<12} {'AP@0.75':<12}")
print("-" * 48)
for ep in sorted(eval_results.keys()):
    er = eval_results[ep]
    print(f"{ep:<8} {er.get('AP', 'N/A'):<16} {er.get('AP50', 'N/A'):<12} {er.get('AP75', 'N/A'):<12}")

print()
print("脚本执行完毕。")
