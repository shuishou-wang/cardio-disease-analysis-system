"""
实验四：U-Net脑部肿瘤CT分割 - 真实结果图生成
从eval_data.json和模型推理生成4张核心结果图
"""

import json
import os
import sys
import glob
import random

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import ListedColormap, BoundaryNorm
from PIL import Image

import torch
from torchvision import transforms

# ── Matplotlib规范 ──────────────────────────────────────────────────
OKABE_ITO = ['#000000', '#E69F00', '#56B4E9', '#009E73',
             '#F0E442', '#0072B2', '#D55E00', '#CC79A7']

matplotlib.rcParams.update({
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

# ── 路径配置 ──────────────────────────────────────────────────────
OUTPUT_DIR = r"E:\医学系统设计\实训111\实验报告\exp4_UNet"
WEIGHT_PATH = r"E:\医学系统设计\Test_8_unet_brain\save_weights\best_model.pth"
EVAL_JSON = r"E:\医学系统设计\Test_8_unet_brain\eval_data.json"
TEST_IMG_DIR = r"E:\医学系统设计\数据集\data_brain\data_brain\output\test\images"
TEST_MASK_DIR = r"E:\医学系统设计\数据集\data_brain\data_brain\output\test\masks"

# 图像预处理参数
MEAN = (0.709, 0.381, 0.224)
STD = (0.127, 0.079, 0.043)
IMG_SIZE = (256, 256)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 加载评估数据 ──────────────────────────────────────────────────
with open(EVAL_JSON, 'r', encoding='utf-8') as f:
    eval_data = json.load(f)

epochs = np.array(eval_data['epochs'])
dice = np.array(eval_data['dice'])
confusion = np.array(eval_data['confusion_matrix'])  # shape (2,2)
best_epoch = eval_data['best_epoch']
best_dice = eval_data['best_dice']

print(f"Loaded eval_data: {len(epochs)} epochs, best_dice={best_dice} @ epoch {best_epoch}")

# ══════════════════════════════════════════════════════════════════════
# 图1: Dice曲线
# ══════════════════════════════════════════════════════════════════════
print("Generating dice_curve.png ...")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(epochs, dice, color=OKABE_ITO[5], linewidth=1.5, marker='o',
        markersize=3, label='Dice Coefficient')

# 标注best point
ax.axhline(y=best_dice, color=OKABE_ITO[6], linestyle='--', linewidth=0.8, alpha=0.7)
ax.axvline(x=best_epoch, color=OKABE_ITO[6], linestyle='--', linewidth=0.8, alpha=0.7)
ax.plot(best_epoch, best_dice, 'o', color=OKABE_ITO[6], markersize=10,
        markerfacecolor='none', markeredgewidth=2, zorder=5)
ax.annotate(
    f'Best Dice = {best_dice:.4f}\n(Epoch {best_epoch})',
    xy=(best_epoch, best_dice),
    xytext=(best_epoch - 10, best_dice - 0.08),
    fontsize=9,
    arrowprops=dict(arrowstyle='->', color=OKABE_ITO[6], lw=1.2),
    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=OKABE_ITO[6], alpha=0.8),
    color=OKABE_ITO[6], fontweight='bold',
)

ax.set_xlabel('Epoch')
ax.set_ylabel('Dice Coefficient')
ax.set_title('U-Net Training Dice Curve (Brain Tumor CT Segmentation)')
ax.legend(loc='lower right')
ax.set_xlim(epochs[0] - 0.5, epochs[-1] + 0.5)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
ax.xaxis.set_major_locator(mticker.MultipleLocator(10))

fig.savefig(os.path.join(OUTPUT_DIR, 'dice_curve.png'))
plt.close(fig)
print("  -> dice_curve.png saved.")

# ══════════════════════════════════════════════════════════════════════
# 图2: 混淆矩阵
# ══════════════════════════════════════════════════════════════════════
print("Generating confusion_matrix.png ...")

cm = confusion.astype(np.float64)
cm_row_norm = cm / cm.sum(axis=1, keepdims=True) * 100  # 行归一化百分比

labels = ['Background', 'Tumor']
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

# 左图: 原始计数
ax0 = axes[0]
im0 = ax0.imshow(cm, cmap='Blues', aspect='equal')
for i in range(2):
    for j in range(2):
        val = int(cm[i, j])
        text_color = 'white' if val > cm.max() / 2 else 'black'
        # 用科学计数法显示大数
        if val >= 1e6:
            txt = f'{val/1e6:.2f}M'
        else:
            txt = f'{val:,}'
        ax0.text(j, i, txt, ha='center', va='center', fontsize=10,
                 color=text_color, fontweight='bold')
ax0.set_xticks([0, 1])
ax0.set_xticklabels(labels)
ax0.set_yticks([0, 1])
ax0.set_yticklabels(labels)
ax0.set_xlabel('Predicted')
ax0.set_ylabel('True')
ax0.set_title('Confusion Matrix (Pixel Count)')

# 右图: 行归一化百分比
ax1 = axes[1]
im1 = ax1.imshow(cm_row_norm, cmap='Oranges', aspect='equal')
for i in range(2):
    for j in range(2):
        val = cm_row_norm[i, j]
        text_color = 'white' if val > 50 else 'black'
        ax1.text(j, i, f'{val:.2f}%', ha='center', va='center', fontsize=10,
                 color=text_color, fontweight='bold')
ax1.set_xticks([0, 1])
ax1.set_xticklabels(labels)
ax1.set_yticks([0, 1])
ax1.set_yticklabels(labels)
ax1.set_xlabel('Predicted')
ax1.set_ylabel('True')
ax1.set_title('Confusion Matrix (Row-Normalized %)')

fig.suptitle('Pixel-Level Confusion Matrix for U-Net Brain Tumor Segmentation',
             fontsize=11, fontweight='bold', y=1.02)

# 添加colorbar
fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, format='%.2e')
fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, format='%.1f%%')

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
plt.close(fig)
print("  -> confusion_matrix.png saved.")

# ══════════════════════════════════════════════════════════════════════
# 图3 & 图4: 模型推理
# ══════════════════════════════════════════════════════════════════════
print("Loading U-Net model ...")

sys.path.insert(0, r'E:\医学系统设计\Test_8_unet_brain')
from src import UNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Using device: {device}")

model = UNet(in_channels=3, num_classes=2, base_c=32)
checkpoint = torch.load(WEIGHT_PATH, map_location='cpu', weights_only=False)
if 'model' in checkpoint:
    model.load_state_dict(checkpoint['model'])
else:
    model.load_state_dict(checkpoint)
model.to(device)
model.eval()

# 预处理管道
preprocess = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

# ── 匹配图像与掩膜 ────────────────────────────────────────────────
img_files = sorted(glob.glob(os.path.join(TEST_IMG_DIR, '*.[jJ][pP][gG]')) +
                   glob.glob(os.path.join(TEST_IMG_DIR, '*.[pP][nN][gG]')))

paired = []
for img_path in img_files:
    img_stem = os.path.splitext(os.path.basename(img_path))[0]
    # 尝试jpg和png
    mask_path = os.path.join(TEST_MASK_DIR, img_stem + '.png')
    if not os.path.exists(mask_path):
        mask_path = os.path.join(TEST_MASK_DIR, img_stem + '.jpg')
    if os.path.exists(mask_path):
        paired.append((img_path, mask_path))

print(f"  Found {len(paired)} paired test images.")
assert len(paired) > 0, "No paired images found!"

# 随机选择（可复现）
random.seed(42)
selected = random.sample(paired, min(10, len(paired)))

# 选择前6张给prediction_overlay，前4张给prediction_comparison
overlay_samples = selected[:6]
comparison_samples = selected[:4]


def predict_mask(model, img_path, device):
    """加载图像、推理、返回numpy数组(H,W)"""
    img = Image.open(img_path).convert('RGB')
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
    if isinstance(output, dict):
        logits = output['out']
    else:
        logits = output
    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()  # (H,W), values 0 or 1
    return img, pred


def resize_to_match(arr, target_size):
    """将numpy数组resize到target_size (H,W)"""
    img = Image.fromarray(arr.astype(np.uint8) if arr.max() > 1 else (arr * 255).astype(np.uint8))
    img = img.resize(target_size, Image.NEAREST)
    arr_resized = np.array(img)
    if arr.max() <= 1:
        arr_resized = (arr_resized > 127).astype(np.uint8)
    return arr_resized


# ── 图3: prediction_overlay (6张, 2×3) ────────────────────────────
print("Generating prediction_overlay.png ...")

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes_flat = axes.flatten()

for idx, (img_path, mask_path) in enumerate(overlay_samples):
    img, pred_mask = predict_mask(model, img_path, device)
    gt_mask = np.array(Image.open(mask_path).convert('L'))
    # 确保pred_mask大小和原图一致
    pred_mask_resized = resize_to_match(pred_mask, (img.size[1], img.size[0]))
    # resize原图到统一大小
    img_resized = img.resize(IMG_SIZE, Image.BILINEAR)
    img_arr = np.array(img_resized)
    # pred_mask已经是256x256 (模型输入输出就是这个尺寸), 直接用
    pred_for_overlay = resize_to_match(pred_mask, IMG_SIZE)

    ax = axes_flat[idx]
    ax.imshow(img_arr)
    # 创建红色overlay (仅在肿瘤区域)
    overlay = np.zeros_like(img_arr, dtype=np.float32)
    overlay[pred_for_overlay == 1] = [1.0, 0.2, 0.2]
    # 混合
    alpha = 0.4
    mask_bool = pred_for_overlay == 1
    img_f = img_arr.astype(np.float32) / 255.0
    blended = img_f.copy()
    blended[mask_bool] = img_f[mask_bool] * (1 - alpha) + overlay[mask_bool] * alpha
    ax.imshow((blended * 255).astype(np.uint8))
    tumor_pixels = mask_bool.sum()
    ax.set_title(f'#{idx+1}  Tumor pixels: {tumor_pixels:,}', fontsize=9)
    ax.axis('off')

fig.suptitle('U-Net Brain Tumor Segmentation Results (Test Set)',
             fontsize=12, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUTPUT_DIR, 'prediction_overlay.png'))
plt.close(fig)
print("  -> prediction_overlay.png saved.")

# ── 图4: prediction_comparison (4列对比, 最核心) ───────────────────
print("Generating prediction_comparison.png ...")

fig, axes = plt.subplots(4, 4, figsize=(14, 14))

for row, (img_path, mask_path) in enumerate(comparison_samples):
    img, pred_mask = predict_mask(model, img_path, device)
    gt_raw = np.array(Image.open(mask_path).convert('L'))

    # Resize
    img_resized = img.resize(IMG_SIZE, Image.BILINEAR)
    gt_resized = resize_to_match((gt_raw > 127).astype(np.uint8), IMG_SIZE)
    pred_resized = resize_to_match(pred_mask, IMG_SIZE)

    img_arr = np.array(img_resized)

    # GT和Pred二值化
    gt_bin = (gt_resized > 0).astype(np.uint8)
    pred_bin = (pred_resized > 0).astype(np.uint8)

    # TP/FP/FN
    tp = (gt_bin == 1) & (pred_bin == 1)
    fp = (gt_bin == 0) & (pred_bin == 1)
    fn = (gt_bin == 1) & (pred_bin == 0)

    # 第0列: 原图
    axes[row, 0].imshow(img_arr)
    axes[row, 0].set_title('Original' if row == 0 else '', fontsize=10)
    axes[row, 0].set_ylabel(f'Sample {row+1}', fontsize=10, fontweight='bold')
    axes[row, 0].axis('off')

    # 第1列: Ground Truth
    axes[row, 1].imshow(img_arr, cmap='gray')
    gt_overlay = np.zeros_like(img_arr, dtype=np.float32)
    gt_overlay[gt_bin == 1] = [0.0, 0.8, 0.45]  # green
    blended_gt = img_arr.astype(np.float32) / 255.0
    blended_gt[gt_bin == 1] = blended_gt[gt_bin == 1] * 0.5 + gt_overlay[gt_bin == 1] * 0.5
    axes[row, 1].imshow((blended_gt * 255).astype(np.uint8))
    axes[row, 1].set_title('Ground Truth' if row == 0 else '', fontsize=10)
    axes[row, 1].axis('off')

    # 第2列: Prediction
    axes[row, 2].imshow(img_arr, cmap='gray')
    pred_overlay = np.zeros_like(img_arr, dtype=np.float32)
    pred_overlay[pred_bin == 1] = [0.0, 0.45, 0.7]  # blue
    blended_pred = img_arr.astype(np.float32) / 255.0
    blended_pred[pred_bin == 1] = blended_pred[pred_bin == 1] * 0.5 + pred_overlay[pred_bin == 1] * 0.5
    axes[row, 2].imshow((blended_pred * 255).astype(np.uint8))
    axes[row, 2].set_title('Prediction' if row == 0 else '', fontsize=10)
    axes[row, 2].axis('off')

    # 第3列: Overlay (TP黄/FP红/FN蓝)
    axes[row, 3].imshow(img_arr, cmap='gray')
    overlay_img = np.zeros_like(img_arr, dtype=np.float32)
    overlay_img[tp] = [1.0, 0.88, 0.26]    # yellow for TP (OKABE_ITO[4] ~ yellow)
    overlay_img[fp] = [0.84, 0.37, 0.0]    # red for FP (OKABE_ITO[6])
    overlay_img[fn] = [0.0, 0.45, 0.7]     # blue for FN (OKABE_ITO[5])
    blended = img_arr.astype(np.float32) / 255.0
    has_overlap = tp | fp | fn
    blended[has_overlap] = blended[has_overlap] * 0.3 + overlay_img[has_overlap] * 0.7
    axes[row, 3].imshow((blended * 255).astype(np.uint8))
    dice_sample = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum() + 1e-8)
    axes[row, 3].set_title('Overlay (TP/FP/FN)' if row == 0 else '', fontsize=10)
    axes[row, 3].axis('off')

    # 在最后一行图的第三列下面加一个公共legend (只画一次)
    if row == 3:
        # 在最后一行最后一列图下方添加图例说明
        pass

# 添加公共图例
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#E69F00', edgecolor='black', label='True Positive'),
    Patch(facecolor='#D55E00', edgecolor='black', label='False Positive'),
    Patch(facecolor='#0072B2', edgecolor='black', label='False Negative'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=10,
           bbox_to_anchor=(0.5, -0.01), frameon=True, edgecolor='black')

fig.suptitle('U-Net Brain Tumor Segmentation: Detailed Comparison',
             fontsize=13, fontweight='bold')
fig.tight_layout(rect=[0, 0.04, 1, 0.97])
fig.savefig(os.path.join(OUTPUT_DIR, 'prediction_comparison.png'))
plt.close(fig)
print("  -> prediction_comparison.png saved.")

print("\n" + "=" * 60)
print("All 4 figures generated successfully in:")
print(f"  {OUTPUT_DIR}")
print("=" * 60)
print("  dice_curve.png             - Dice coefficient over 50 epochs")
print("  confusion_matrix.png       - Pixel-level confusion matrix")
print("  prediction_overlay.png     - 6 test set segmentation results")
print("  prediction_comparison.png  - 4-column detailed comparison")
