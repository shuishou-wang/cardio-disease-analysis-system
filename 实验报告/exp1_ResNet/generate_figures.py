"""Generate Grad-CAM heatmap and dataset distribution chart for Exp1 ResNet34."""

import os, sys, glob, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ── Scientific plotting style (CJK-compatible) ────────────────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# ── Paths ───────────────────────────────────────────────────────────────────
DATA_ROOT = r"E:\医学系统设计\数据集\COVID-19_Radiography_Database\split"
MODEL_PATH = r"E:\医学系统设计\resnet\resnet34_covid.pth"
OUT_DIR = r"E:\医学系统设计\实训111\实验报告\exp1_ResNet"
os.makedirs(OUT_DIR, exist_ok=True)

CLASSES = ["COVID", "NORMAL", "Viral Pneumonia"]
CLASS_LABELS_CN = ["COVID-19", "正常", "病毒性肺炎"]

# ── Transforms ──────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Load model ──────────────────────────────────────────────────────────────
print("Loading model ...")
model = models.resnet34(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)
state = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(state)
model.eval()
print("Model loaded.")

# ── Grad-CAM class ──────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self.forward_hook)
        target_layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.activations = output.detach()

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class):
        output = self.model(input_tensor)
        self.model.zero_grad()
        output[0, target_class].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear")
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().numpy()


# ═══════════════════════════════════════════════════════════════════════════
# 1. Grad-CAM Heatmap
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Grad-CAM heatmap ...")

target_layer = model.layer4
gradcam = GradCAM(model, target_layer)

SAMPLES_PER_CLASS = 2
fig = plt.figure(figsize=(12, 8))
gs = GridSpec(SAMPLES_PER_CLASS, 3, figure=fig, hspace=0.35, wspace=0.25)

for col_idx, cls_name in enumerate(CLASSES):
    # Pick 2 random test images
    cls_dir = os.path.join(DATA_ROOT, "test", cls_name)
    imgs = glob.glob(os.path.join(cls_dir, "*.png"))
    random.seed(42 + col_idx)
    chosen = random.sample(imgs, min(SAMPLES_PER_CLASS, len(imgs)))

    for row_idx, img_path in enumerate(chosen):
        # Load original image (for display)
        orig_pil = Image.open(img_path).convert("RGB")
        orig_resized = orig_pil.resize((224, 224))

        # Preprocess for model
        input_tensor = transform(orig_pil).unsqueeze(0)

        # Forward pass to get prediction
        with torch.enable_grad():
            output = model(input_tensor)
            pred_class = output.argmax(dim=1).item()

        # Generate Grad-CAM
        cam = gradcam.generate(input_tensor.clone(), pred_class)

        # ── Left: original image ──
        ax_orig = fig.add_subplot(gs[row_idx, col_idx])
        ax_orig.imshow(orig_resized)
        if row_idx == 0:
            ax_orig.set_title(CLASS_LABELS_CN[col_idx], fontsize=12, fontweight="bold")
        ax_orig.set_xlabel(
            f"Pred: {CLASSES[pred_class]}", fontsize=8,
            color="green" if pred_class == col_idx else "red",
        )
        ax_orig.set_yticks([])
        ax_orig.set_xticks([])

        # ── Right: overlay (use twin axes) ──
        # Instead, we use 2 columns per class with GridSpec, but for simplicity
        # we overlay on the same axis using a separate approach
        # Actually let's just show overlay next to original
        # We need 2 rows x (3*2=6) columns... let me redo

print("  Switching to 2-column-per-class layout ...")
plt.close("all")

# Better layout: 2 rows x 6 columns (orig | overlay for each class)
fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))

for col_idx, cls_name in enumerate(CLASSES):
    cls_dir = os.path.join(DATA_ROOT, "test", cls_name)
    imgs = glob.glob(os.path.join(cls_dir, "*.png"))
    random.seed(42 + col_idx)
    chosen = random.sample(imgs, min(SAMPLES_PER_CLASS, len(imgs)))

    for row_idx, img_path in enumerate(chosen):
        orig_pil = Image.open(img_path).convert("RGB")
        orig_resized = orig_pil.resize((224, 224))

        input_tensor = transform(orig_pil).unsqueeze(0)

        with torch.enable_grad():
            output = model(input_tensor)
            pred_class = output.argmax(dim=1).item()
            pred_prob = F.softmax(output, dim=1)[0, pred_class].item()

        cam = gradcam.generate(input_tensor.clone(), pred_class)

        col_base = col_idx * 2

        # Original image
        ax0 = axes[row_idx, col_base]
        ax0.imshow(np.array(orig_resized))
        ax0.set_yticks([])
        ax0.set_xticks([])
        if row_idx == 0:
            ax0.set_title(CLASS_LABELS_CN[col_idx], fontsize=12,
                          fontweight="bold", pad=8)

        pred_label = CLASSES[pred_class]
        color = "green" if pred_class == col_idx else "red"
        ax0.set_xlabel(f"{pred_label}\n({pred_prob:.1%})", fontsize=8,
                       color=color, labelpad=4)

        # Grad-CAM overlay
        ax1 = axes[row_idx, col_base + 1]
        ax1.imshow(np.array(orig_resized))
        im = ax1.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax1.set_yticks([])
        ax1.set_xticks([])
        if row_idx == 0:
            ax1.set_title("Grad-CAM", fontsize=10, color="#555555", pad=8)
        ax1.set_xlabel(f"True: {CLASS_LABELS_CN[col_idx]}", fontsize=8,
                       color="#555555", labelpad=4)

# Add a colorbar
cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
cb = fig.colorbar(im, cax=cbar_ax, label="Activation Intensity")

fig.suptitle("Grad-CAM 可视化 — ResNet34 COVID-19 肺炎分类", fontsize=14,
             fontweight="bold", y=1.02)

out_path = os.path.join(OUT_DIR, "gradcam_real.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
print(f"  Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Dataset Distribution
# ═══════════════════════════════════════════════════════════════════════════
print("Generating dataset distribution chart ...")

counts = {}
for split in ["train", "val", "test"]:
    counts[split] = {}
    for cls in CLASSES:
        cls_dir = os.path.join(DATA_ROOT, split, cls)
        n = len(glob.glob(os.path.join(cls_dir, "*.png")))
        counts[split][cls] = n

x = np.arange(len(CLASSES))
width = 0.25
colors = ["#4C72B0", "#DD8452", "#55A868"]
splits = ["train", "val", "test"]
split_cn = {"train": "训练集", "val": "验证集", "test": "测试集"}

fig, ax = plt.subplots(figsize=(8, 5))

for i, sp in enumerate(splits):
    vals = [counts[sp][c] for c in CLASSES]
    bars = ax.bar(x + (i - 1) * width, vals, width,
                  label=split_cn[sp], color=colors[i], edgecolor="white",
                  linewidth=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
                str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(CLASS_LABELS_CN, fontsize=11)
ax.set_ylabel("样本数量", fontsize=11)
ax.set_title("数据集各类别样本分布", fontsize=13, fontweight="bold")
ax.legend(fontsize=10, loc="upper right")
ax.set_ylim(0, max(counts["train"].values()) * 1.18)

# Summary annotation
total = sum(counts[s][c] for s in splits for c in CLASSES)
ax.annotate(f"总计: {total} 张影像", xy=(0.02, 0.95),
            xycoords="axes fraction", fontsize=9, color="#555555",
            fontstyle="italic")

out_path2 = os.path.join(OUT_DIR, "dataset_distribution.png")
fig.savefig(out_path2, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {out_path2}")

print("\nDone. Both figures generated successfully.")
