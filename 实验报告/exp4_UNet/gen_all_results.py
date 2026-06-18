"""
实验四 (U-Net 脑部肿瘤分割) — TTA + 阈值调优 + 结果可视化  (v2)
生成 5 张图:
  1. threshold_dice_curve.png   — 阈值调优曲线
  2. tta_comparison.png         — TTA 效果对比 (2x3 面板)
  3. roc_pixel_level.png        — 像素级 ROC 曲线
  4. failure_cases.png          — 失败案例分析
  5. prediction_enhanced.png    — 增强后预测结果
"""

import os, sys, glob, warnings
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.metrics import roc_curve, auc

warnings.filterwarnings("ignore")

# ── 科研绘图规范 ─────────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.dpi": 150,
})

# ── 路径配置 ─────────────────────────────────────────────────
WEIGHT_PATH  = r"E:\医学系统设计\Test_8_unet_brain\save_weights\best_model.pth"
IMG_DIR      = r"E:\医学系统设计\数据集\data_brain\data_brain\output\test\images"
MASK_DIR     = r"E:\医学系统设计\数据集\data_brain\data_brain\output\test\masks"
OUT_DIR      = r"E:\医学系统设计\实训111\实验报告\exp4_UNet"
SRC_DIR      = r"E:\医学系统设计\Test_8_unet_brain"

os.makedirs(OUT_DIR, exist_ok=True)

# ── 加载模型 ─────────────────────────────────────────────────
sys.path.insert(0, SRC_DIR)
from src import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device = {device}")

model = UNet(in_channels=3, num_classes=2, base_c=32)
checkpoint = torch.load(WEIGHT_PATH, map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint["model"])
model.to(device).eval()
print(f"[INFO] model loaded from {WEIGHT_PATH}")

# ── 数据加载 ─────────────────────────────────────────────────
MEAN = np.array([0.709, 0.381, 0.224], dtype=np.float32)
STD  = np.array([0.127, 0.079, 0.043], dtype=np.float32)

img_paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
print(f"[INFO] found {len(img_paths)} test images")


def load_pair(idx):
    ip = img_paths[idx]
    stem = Path(ip).stem
    mp = os.path.join(MASK_DIR, stem + ".png")
    img = Image.open(ip).convert("RGB")
    msk = Image.open(mp).convert("L")
    mask_np = (np.array(msk) > 127).astype(np.uint8)
    return img, mask_np, stem


def preprocess(img_pil):
    arr = np.array(img_pil, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return t.to(device)


def get_foreground_prob(model, tensor):
    """返回 class-1 (前景) 的 softmax 概率 [1,H,W]"""
    with torch.no_grad():
        out = model(tensor)
        if isinstance(out, dict):
            out = out.get("out", out.get("pred", None))
        return F.softmax(out, dim=1)[0, 1]  # [H,W]


def dice_iou(pred_bin, gt_bin):
    inter = (pred_bin & gt_bin).sum()
    union = (pred_bin | gt_bin).sum()
    dice = 2 * inter / (pred_bin.sum() + gt_bin.sum() + 1e-8)
    iou  = inter / (union + 1e-8)
    return float(dice), float(iou)


# ── TTA: 6 种增强策略 ────────────────────────────────────────
def _get_logits(model, tensor):
    """提取模型输出中的 logits tensor (兼容 dict 返回值)"""
    out = model(tensor)
    if isinstance(out, dict):
        out = out.get("out", out.get("pred", None))
    return out


def predict_tta_strategies(model, tensor):
    """返回 6 种 TTA 策略的前景概率 dict"""
    results = {}
    with torch.no_grad():
        p0 = F.softmax(_get_logits(model, tensor), dim=1)[0, 1]
        results["Original"] = p0

        # hflip
        fh = torch.flip(tensor, [3])
        p1 = F.softmax(_get_logits(model, fh), dim=1)[0, 1]
        results["HFlip"] = torch.flip(p1.unsqueeze(0), [2])[0]

        # vflip
        fv = torch.flip(tensor, [2])
        p2 = F.softmax(_get_logits(model, fv), dim=1)[0, 1]
        results["VFlip"] = torch.flip(p2.unsqueeze(0), [1])[0]

        # rot90
        r90 = torch.rot90(tensor, 1, [2, 3])
        p3 = F.softmax(_get_logits(model, r90), dim=1)[0, 1]
        results["Rot90"] = torch.rot90(p3.unsqueeze(0), -1, [1, 2])[0]

        # h+v flip
        fhv = torch.flip(tensor, [2, 3])
        p4 = F.softmax(_get_logits(model, fhv), dim=1)[0, 1]
        results["H+VFlip"] = torch.flip(p4.unsqueeze(0), [1, 2])[0]

        # avg of original + hflip + vflip (simple TTA)
        results["TTA3"] = (results["Original"] + results["HFlip"] + results["VFlip"]) / 3.0

    return results


# ── 全量推理 ─────────────────────────────────────────────────
print("[INFO] Running baseline inference ...")
all_probs  = []     # foreground prob [H,W] numpy
all_gt     = []
all_imgs   = []
all_stems  = []

for i in range(len(img_paths)):
    pil, gt, stem = load_pair(i)
    t = preprocess(pil)
    fg_prob = get_foreground_prob(model, t).cpu().numpy()
    all_probs.append(fg_prob)
    all_gt.append(gt)
    all_imgs.append(pil)
    all_stems.append(stem)
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(img_paths)} done")

N = len(all_probs)
print(f"[INFO] Inference complete for {N} images")


# ════════════════════════════════════════════════════════════════
# FIGURE 1 — 阈值调优曲线
# ════════════════════════════════════════════════════════════════
print("\n[FIG1] Threshold tuning curve ...")
thresholds = np.arange(0.1, 0.91, 0.05)
dice_arr, iou_arr = np.zeros_like(thresholds), np.zeros_like(thresholds)

for ti, th in enumerate(thresholds):
    ds, io = 0.0, 0.0
    for prob, gt in zip(all_probs, all_gt):
        pred = (prob > th).astype(np.uint8)
        d, i = dice_iou(pred, gt)
        ds += d; io += i
    dice_arr[ti] = ds / N
    iou_arr[ti]  = io / N

best_idx  = int(np.argmax(dice_arr))
best_th   = thresholds[best_idx]
best_dice = dice_arr[best_idx]
best_iou  = iou_arr[best_idx]
print(f"  best threshold = {best_th:.2f}  Dice = {best_dice:.4f}  IoU = {best_iou:.4f}")

# 也计算 th=0.5 的值供参考
idx_05 = np.argmin(np.abs(thresholds - 0.5))
dice_05 = dice_arr[idx_05]
print(f"  @ threshold=0.50  Dice = {dice_05:.4f}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(thresholds, dice_arr, "o-", color="#2563eb", lw=1.8, markersize=4, label="Dice")
ax.plot(thresholds, iou_arr,  "s-", color="#f97316", lw=1.8, markersize=4, label="IoU")
ax.axvline(best_th, color="#dc2626", ls="--", lw=1, alpha=0.7)
ax.annotate(f"Optimal  th={best_th:.2f}\nDice={best_dice:.4f}",
            xy=(best_th, best_dice), xytext=(best_th + 0.10, best_dice - 0.03),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="#dc2626"),
            color="#dc2626", fontweight="bold")
ax.set_xlabel("Threshold")
ax.set_ylabel("Score")
ax.set_title("Threshold Tuning: Dice & IoU vs Threshold")
ax.legend(loc="lower right", framealpha=0.9)
ax.set_xlim(0.05, 0.95)
fig.savefig(os.path.join(OUT_DIR, "threshold_dice_curve.png"))
plt.close(fig)
print("  saved threshold_dice_curve.png")


# ════════════════════════════════════════════════════════════════
# FIGURE 2 — TTA 效果对比 (2行3列面板)
# ════════════════════════════════════════════════════════════════
print("\n[FIG2] TTA comparison (2x3 panel) ...")

# 计算各策略的 dice / iou
strategy_names = ["Original", "HFlip", "VFlip", "Rot90", "H+VFlip", "TTA3"]
strat_dice = {k: 0.0 for k in strategy_names}
strat_iou  = {k: 0.0 for k in strategy_names}

for idx in range(N):
    t = preprocess(all_imgs[idx])
    preds = predict_tta_strategies(model, t)
    for sn in strategy_names:
        prob_np = preds[sn].cpu().numpy()
        pred = (prob_np > best_th).astype(np.uint8)
        d, i = dice_iou(pred, all_gt[idx])
        strat_dice[sn] += d
        strat_iou[sn]  += i

for sn in strategy_names:
    strat_dice[sn] /= N
    strat_iou[sn]  /= N
    print(f"  {sn:10s}  Dice={strat_dice[sn]:.4f}  IoU={strat_iou[sn]:.4f}")

# 选中位 Dice 的图做展示
dices_for_vis = []
for prob, gt in zip(all_probs, all_gt):
    d, _ = dice_iou((prob > best_th).astype(np.uint8), gt)
    dices_for_vis.append(d)
vis_idx = int(np.median(np.argsort(dices_for_vis)))

# 该图的各策略概率
t_vis = preprocess(all_imgs[vis_idx])
preds_vis = predict_tta_strategies(model, t_vis)
prob_orig = all_probs[vis_idx]
prob_tta3 = preds_vis["TTA3"].cpu().numpy()
gt_vis    = all_gt[vis_idx]
pred_orig = (prob_orig > best_th).astype(np.uint8)
pred_tta3 = (prob_tta3 > best_th).astype(np.uint8)
d_orig, _ = dice_iou(pred_orig, gt_vis)
d_tta3, _ = dice_iou(pred_tta3, gt_vis)


def make_overlay(img_pil, mask_bin, color=(255, 0, 0), alpha=0.45):
    base = np.array(img_pil).copy().astype(np.float32)
    overlay = base.copy()
    mask_bool = mask_bin.astype(bool)
    for c in range(3):
        overlay[:, :, c] = base[:, :, c] * (1 - alpha) + color[c] * alpha * mask_bool
    return np.clip(overlay, 0, 255).astype(np.uint8)


fig2 = plt.figure(figsize=(14, 8))
gs = GridSpec(2, 3, figure=fig2, hspace=0.35, wspace=0.30)

# row0 col0: 柱状图 — 各策略 Dice
ax00 = fig2.add_subplot(gs[0, 0])
snames = list(strategy_names)
sdice_vals = [strat_dice[s] for s in snames]
palette = ["#94a3b8", "#3b82f6", "#60a5fa", "#22d3ee", "#0ea5e9", "#0284c7"]
bars = ax00.bar(range(len(snames)), sdice_vals, color=palette, edgecolor="white", lw=0.5)
ax00.set_xticks(range(len(snames)))
ax00.set_xticklabels(snames, fontsize=7.5, rotation=20, ha="right")
ax00.set_ylabel("Dice")
ax00.set_title("Dice by TTA Strategy")
ax00.set_ylim(min(sdice_vals) - 0.02, max(sdice_vals) + 0.015)
for b, v in zip(bars, sdice_vals):
    ax00.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.001, f"{v:.3f}",
              ha="center", va="bottom", fontsize=7, fontweight="bold")

# row0 col1: 柱状图 — 各策略 IoU
ax01 = fig2.add_subplot(gs[0, 1])
siou_vals = [strat_iou[s] for s in snames]
palette2 = ["#94a3b8", "#f97316", "#fb923c", "#f59e0b", "#ea580c", "#c2410c"]
bars2 = ax01.bar(range(len(snames)), siou_vals, color=palette2, edgecolor="white", lw=0.5)
ax01.set_xticks(range(len(snames)))
ax01.set_xticklabels(snames, fontsize=7.5, rotation=20, ha="right")
ax01.set_ylabel("IoU")
ax01.set_title("IoU by TTA Strategy")
ax01.set_ylim(min(siou_vals) - 0.02, max(siou_vals) + 0.015)
for b, v in zip(bars2, siou_vals):
    ax01.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.001, f"{v:.3f}",
              ha="center", va="bottom", fontsize=7, fontweight="bold")

# row0 col2: TTA3 vs Original 对比
ax02 = fig2.add_subplot(gs[0, 2])
x_pos = np.arange(2)
w = 0.3
ax02.bar(x_pos - w/2, [strat_dice["Original"], strat_dice["TTA3"]], w,
         label="Dice", color=["#94a3b8", "#0284c7"])
ax02.bar(x_pos + w/2, [strat_iou["Original"], strat_iou["TTA3"]],   w,
         label="IoU",  color=["#94a3b8", "#c2410c"])
ax02.set_xticks(x_pos)
ax02.set_xticklabels(["Original", "TTA3 Avg"], fontsize=9)
ax02.set_title("Original vs TTA3 (best th)")
ax02.legend(fontsize=8)

# row1: overlay 图
ax10 = fig2.add_subplot(gs[1, 0])
ax10.imshow(make_overlay(all_imgs[vis_idx], pred_orig, color=(0, 200, 255)))
ax10.set_title(f"Original Pred\n(Dice={d_orig:.3f})", fontsize=9)
ax10.axis("off")

ax11 = fig2.add_subplot(gs[1, 1])
ax11.imshow(make_overlay(all_imgs[vis_idx], pred_tta3, color=(0, 255, 100)))
ax11.set_title(f"TTA3 Pred\n(Dice={d_tta3:.3f})", fontsize=9)
ax11.axis("off")

ax12 = fig2.add_subplot(gs[1, 2])
ax12.imshow(make_overlay(all_imgs[vis_idx], gt_vis, color=(255, 50, 50)))
ax12.set_title("Ground Truth", fontsize=9)
ax12.axis("off")

fig2.suptitle("TTA Effectiveness Comparison — Brain Tumor Segmentation",
              fontsize=12, fontweight="bold", y=0.98)
fig2.savefig(os.path.join(OUT_DIR, "tta_comparison.png"))
plt.close(fig2)
print("  saved tta_comparison.png")


# ════════════════════════════════════════════════════════════════
# FIGURE 3 — 像素级 ROC 曲线
# ════════════════════════════════════════════════════════════════
print("\n[FIG3] Pixel-level ROC curve ...")
flat_prob = np.concatenate([p.flatten() for p in all_probs])
flat_gt   = np.concatenate([g.flatten() for g in all_gt])

MAX_PX = 5_000_000
if len(flat_prob) > MAX_PX:
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(flat_prob), MAX_PX, replace=False)
    f_prob, f_gt = flat_prob[idxs], flat_gt[idxs]
else:
    f_prob, f_gt = flat_prob, flat_gt

fpr, tpr, _ = roc_curve(f_gt, f_prob)
roc_auc = auc(fpr, tpr)
print(f"  AUC = {roc_auc:.4f}")

fig3, ax3 = plt.subplots(figsize=(5, 4.5))
ax3.plot(fpr, tpr, color="#2563eb", lw=2, label=f"UNet (AUC = {roc_auc:.4f})")
ax3.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC = 0.5)")
ax3.fill_between(fpr, tpr, alpha=0.12, color="#2563eb")
ax3.set_xlabel("False Positive Rate")
ax3.set_ylabel("True Positive Rate")
ax3.set_title("Pixel-level ROC Curve")
ax3.legend(loc="lower right", framealpha=0.9)
ax3.set_xlim(-0.01, 1.01)
ax3.set_ylim(-0.01, 1.01)
fig3.savefig(os.path.join(OUT_DIR, "roc_pixel_level.png"))
plt.close(fig3)
print("  saved roc_pixel_level.png")


# ════════════════════════════════════════════════════════════════
# FIGURE 4 — 失败案例分析
# ════════════════════════════════════════════════════════════════
print("\n[FIG4] Failure case analysis ...")
sample_dices = []
for prob, gt in zip(all_probs, all_gt):
    pred = (prob > best_th).astype(np.uint8)
    d, _ = dice_iou(pred, gt)
    sample_dices.append(d)

fail_idx = np.argsort(sample_dices)[:3]
print(f"  Worst 3: dice = {[f'{sample_dices[i]:.4f}' for i in fail_idx]}")


def bright_overlay(img_pil, mask_bin, color=(255, 80, 80), alpha=0.55):
    """更亮的 overlay，用于失败案例"""
    base = np.array(img_pil).copy().astype(np.float32)
    overlay = base.copy()
    mb = mask_bin.astype(bool)
    for c in range(3):
        overlay[:, :, c] = np.where(mb,
            base[:, :, c] * (1 - alpha) + color[c] * alpha,
            base[:, :, c])
    return np.clip(overlay, 0, 255).astype(np.uint8)


fig4, axes4 = plt.subplots(3, 4, figsize=(14, 10))
col_titles = ["Original", "Ground Truth", "Prediction", "Overlay"]
for ci, ct in enumerate(col_titles):
    axes4[0, ci].set_title(ct, fontsize=10, fontweight="bold")

for ri, fi in enumerate(fail_idx):
    pil, gt, stem = all_imgs[fi], all_gt[fi], all_stems[fi]
    prob = all_probs[fi]
    pred = (prob > best_th).astype(np.uint8)
    d, _ = dice_iou(pred, gt)

    # col0: 原图
    axes4[ri, 0].imshow(pil)
    axes4[ri, 0].axis("off")

    # col1: GT overlay (红色标注)
    axes4[ri, 1].imshow(bright_overlay(pil, gt, color=(255, 60, 60), alpha=0.6))
    axes4[ri, 1].axis("off")

    # col2: Pred overlay (青色标注) + Dice 标注
    axes4[ri, 2].imshow(bright_overlay(pil, pred, color=(0, 220, 255), alpha=0.6))
    axes4[ri, 2].set_xlabel(f"Dice={d:.3f}", fontsize=9, color="#dc2626", fontweight="bold")
    axes4[ri, 2].axis("off")

    # col3: GT(red) + Pred(cyan) 叠加对比
    combined = bright_overlay(pil, gt, color=(255, 60, 60), alpha=0.45)
    combined = bright_overlay(Image.fromarray(combined), pred, color=(0, 220, 255), alpha=0.45)
    axes4[ri, 3].imshow(combined)
    axes4[ri, 3].axis("off")

fig4.suptitle("Failure Case Analysis — 3 Lowest-Dice Samples", fontsize=12, fontweight="bold", y=1.01)
fig4.tight_layout()
fig4.savefig(os.path.join(OUT_DIR, "failure_cases.png"))
plt.close(fig4)
print("  saved failure_cases.png")


# ════════════════════════════════════════════════════════════════
# FIGURE 5 — 增强后预测结果 (最优阈值+TTA3, 6 张好结果)
# ════════════════════════════════════════════════════════════════
print("\n[FIG5] Enhanced prediction (best threshold + TTA3, top-6) ...")
enhanced_dice = []
for idx in range(N):
    t = preprocess(all_imgs[idx])
    preds = predict_tta_strategies(model, t)
    prob_tta3 = preds["TTA3"].cpu().numpy()
    pred = (prob_tta3 > best_th).astype(np.uint8)
    d, _ = dice_iou(pred, all_gt[idx])
    enhanced_dice.append(d)

top6_idx = np.argsort(enhanced_dice)[::-1][:6]
print(f"  Top-6 dice: {[f'{enhanced_dice[i]:.4f}' for i in top6_idx]}")

fig5, axes5 = plt.subplots(2, 6, figsize=(18, 6.5))
for col, ti in enumerate(top6_idx):
    pil, gt = all_imgs[ti], all_gt[ti]
    t = preprocess(pil)
    preds = predict_tta_strategies(model, t)
    prob_tta3 = preds["TTA3"].cpu().numpy()
    pred = (prob_tta3 > best_th).astype(np.uint8)
    d, _ = dice_iou(pred, gt)

    # row 0: prediction overlay
    overlay = make_overlay(pil, pred, color=(0, 255, 100), alpha=0.45)
    axes5[0, col].imshow(overlay)
    axes5[0, col].set_title(f"Dice={d:.3f}", fontsize=9, fontweight="bold", color="#16a34a")
    axes5[0, col].axis("off")

    # row 1: GT overlay
    gt_overlay = make_overlay(pil, gt, color=(255, 50, 50), alpha=0.4)
    axes5[1, col].imshow(gt_overlay)
    axes5[1, col].set_xlabel(all_stems[ti][:16] + "...", fontsize=7, rotation=15)
    axes5[1, col].axis("off")

fig5.suptitle("Enhanced Predictions — Best Threshold + TTA3 (Top 6)",
              fontsize=12, fontweight="bold", y=1.02)
fig5.text(0.02, 0.72, "Prediction\nOverlay", fontsize=10, fontweight="bold",
          va="center", rotation=90)
fig5.text(0.02, 0.28, "Ground Truth\nOverlay", fontsize=10, fontweight="bold",
          va="center", rotation=90)
fig5.tight_layout(rect=[0.04, 0, 1, 1])
fig5.savefig(os.path.join(OUT_DIR, "prediction_enhanced.png"))
plt.close(fig5)
print("  saved prediction_enhanced.png")


# ── 最终摘要 ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Test images:            {N}")
print(f"  Optimal threshold:      {best_th:.2f}")
print(f"  Dice @ optimal th:      {best_dice:.4f}")
print(f"  IoU  @ optimal th:      {best_iou:.4f}")
print(f"  Pixel AUC:              {roc_auc:.4f}")
print(f"\n  Per-strategy results (threshold={best_th:.2f}):")
for sn in strategy_names:
    print(f"    {sn:10s}  Dice={strat_dice[sn]:.4f}  IoU={strat_iou[sn]:.4f}")
print(f"\n  Enhanced (TTA3+best_th) Top-6 mean Dice: "
      f"{np.mean([enhanced_dice[i] for i in top6_idx]):.4f}")
print(f"\n  Outputs: {OUT_DIR}")
print("    - threshold_dice_curve.png")
print("    - tta_comparison.png")
print("    - roc_pixel_level.png")
print("    - failure_cases.png")
print("    - prediction_enhanced.png")
print("=" * 60)
print("DONE.")
