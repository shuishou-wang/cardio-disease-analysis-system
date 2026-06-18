"""
Experiment 2 - Faster R-CNN Blood Cell Detection: Generate Real Evaluation Results
==================================================================================
Generates:
  1. pr_curve_real.png        - Precision-Recall curves (per-class + mAP)
  2. per_class_ap_real.png    - Per-class AP bar chart (AP@0.5 and AP@0.5:0.95)
  3. detection_showcase_real.png - 2x3 detection result showcase
"""

import os
import sys
import json
import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT   = Path(r"E:\医学系统设计\Test6_faster_rcnn")
DATA_ROOT = Path(r"E:\医学系统设计\数据集\VOC_blood\VOC_blood\VOCdevkit")
WEIGHTS   = PROJECT / "save_weights_blood_short_20260605" / "resNetFpn-model-2.pth"
OUT_DIR   = Path(r"E:\医学系统设计\实训111\实验报告\exp2_FasterRCNN")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Add project to path so we can import its modules
sys.path.insert(0, str(PROJECT))

from backbone import resnet50_fpn_backbone
from network_files import FasterRCNN, FastRCNNPredictor
import transforms as custom_transforms
from my_dataset_blood import VOCDataSet
from train_utils import get_coco_api_from_dataset, CocoEvaluator

# ---------------------------------------------------------------------------
# Class mapping
# ---------------------------------------------------------------------------
CLASS_DICT = {"background": 0, "rbc": 1, "wbc": 2, "platelets": 3}
CLASS_NAMES = {1: "RBC", 2: "WBC", 3: "Platelets"}
LABEL_MAP  = {str(v): k for k, v in CLASS_DICT.items()}  # "1"->"rbc"

# Okabe-Ito colorblind-safe palette
COLORS = {
    "RBC":       "#D55E00",  # vermillion
    "WBC":       "#0072B2",  # blue
    "Platelets": "#009E73",  # bluish green
    "mAP":       "#CC79A7",  # reddish purple
}

# ---------------------------------------------------------------------------
# Matplotlib scientific style
# ---------------------------------------------------------------------------
mpl_rc = {
    "font.family":      "serif",
    "font.size":        10,
    "axes.titlesize":   11,
    "axes.labelsize":   10,
    "axes.grid":        True,
    "axes.axisbelow":   True,
    "grid.linestyle":   "--",
    "grid.alpha":       0.6,
    "legend.fontsize":  9,
    "legend.framealpha": 0.9,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "figure.dpi":       150,
    "mathtext.default": "regular",
}
matplotlib.rcParams.update(mpl_rc)


# =========================== MODEL ==========================================
def create_model(num_classes: int):
    backbone = resnet50_fpn_backbone(
        pretrain_path=str(PROJECT / "resnet50.pth"), trainable_layers=3
    )
    model = FasterRCNN(backbone=backbone, num_classes=91)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_model(device):
    num_classes = len(CLASS_DICT)  # 4 (background + 3)
    model = create_model(num_classes)
    ckpt = torch.load(str(WEIGHTS), map_location="cpu")
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


# =========================== INFERENCE ======================================
def run_inference(model, device):
    """Run inference on the validation set, return coco-style results + per-image predictions."""
    data_transform = custom_transforms.Compose([custom_transforms.ToTensor()])
    val_dataset = VOCDataSet(
        str(DATA_ROOT), transforms=data_transform, txt_name="val.txt"
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=min(os.cpu_count(), 8),
        pin_memory=True, collate_fn=VOCDataSet.collate_fn,
    )

    coco_gt = get_coco_api_from_dataset(val_dataset)
    coco_evaluator = CocoEvaluator(coco_gt, ["bbox"])

    all_preds = []   # (image_id, boxes_xyxy, labels, scores)
    all_gts  = []   # (image_id, boxes_xyxy, labels)

    cpu = torch.device("cpu")
    with torch.no_grad():
        for images, targets in val_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)
            outputs = [{k: v.to(cpu) for k, v in o.items()} for o in outputs]

            for target, output in zip(targets, outputs):
                img_id = target["image_id"].item()
                res = {img_id: output}
                coco_evaluator.update(res)

                # store for PR curve computation
                gt_boxes = target["boxes"].numpy()
                gt_labels = target["labels"].numpy()
                all_gts.append((img_id, gt_boxes, gt_labels))

                pred_boxes = output["boxes"].numpy()
                pred_labels = output["labels"].numpy()
                pred_scores = output["scores"].numpy()
                all_preds.append((img_id, pred_boxes, pred_labels, pred_scores))

    coco_evaluator.synchronize_between_processes()
    coco_evaluator.accumulate()
    coco_evaluator.summarize()

    coco_eval = coco_evaluator.coco_eval["bbox"]

    # Extract per-class stats
    # coco_eval.eval['precision'] shape: [TxRxKxAxM]
    # T=10 IoU thresholds, R=101 recall thresholds, K=classes, A=area, M=maxDets
    precision = coco_eval.eval["precision"]   # (10, 101, K, 1, 3)
    recall    = coco_eval.eval["recall"]       # (10, K, 1, 3)

    return {
        "coco_eval": coco_eval,
        "precision": precision,
        "recall": recall,
        "all_preds": all_preds,
        "all_gts": all_gts,
        "val_dataset": val_dataset,
    }


# =========================== 1. PR CURVE ====================================
def _make_coco_obj(coco_dict):
    """Create a COCO object from a dict without needing a file path."""
    from pycocotools.coco import COCO as _COCO
    coco = _COCO()
    coco.dataset = coco_dict
    coco.createIndex()
    return coco


def compute_voc_pr_curves(all_preds, all_gts, iou_thresh=0.5):
    """
    Compute precision-recall curve for each class using VOC-style (IoU=0.5).
    Returns: dict[class_id] -> (recall_arr, precision_arr, ap)
    """
    from pycocotools.cocoeval import COCOeval as _COCOeval

    # Build COCO-format gt
    coco_gt_dict = {"images": [], "annotations": [], "categories": []}
    ann_id = 1
    seen_imgs = set()
    for img_id, boxes, labels in all_gts:
        if img_id not in seen_imgs:
            coco_gt_dict["images"].append({"id": img_id, "width": 1, "height": 1})
            seen_imgs.add(img_id)
        for i in range(len(labels)):
            x, y, w, h = float(boxes[i][0]), float(boxes[i][1]), \
                          float(boxes[i][2]-boxes[i][0]), float(boxes[i][3]-boxes[i][1])
            if w <= 0 or h <= 0:
                continue
            coco_gt_dict["annotations"].append({
                "id": ann_id, "image_id": img_id,
                "category_id": int(labels[i]),
                "bbox": [x, y, w, h],
                "area": float(w * h), "iscrowd": 0,
            })
            ann_id += 1
    coco_gt_dict["categories"] = [{"id": i} for i in range(1, 4)]

    coco_gt = _make_coco_obj(coco_gt_dict)

    # Build COCO-format detections
    coco_dt_list = []
    for img_id, boxes, labels, scores in all_preds:
        for i in range(len(scores)):
            x, y, w, h = float(boxes[i][0]), float(boxes[i][1]), \
                          float(boxes[i][2]-boxes[i][0]), float(boxes[i][3]-boxes[i][1])
            if w <= 0 or h <= 0:
                continue
            coco_dt_list.append({
                "image_id": img_id,
                "category_id": int(labels[i]),
                "bbox": [x, y, w, h],
                "score": float(scores[i]),
            })

    if len(coco_dt_list) > 0:
        coco_dt = coco_gt.loadRes(coco_dt_list)
    else:
        coco_dt = _make_coco_obj({"images": [], "annotations": [], "categories": []})

    # Compute VOC-style AP (IoU=0.5 only)
    coco_eval = _COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.iouThrs = [iou_thresh]
    coco_eval.params.maxDets = [100]
    # areaRng default: [[0**2, 1e5**2], [0**2, 32**2], [32**2, 96**2], [96**2, 1e5**2]]
    # areaRngLbl default: ['all', 'small', 'medium', 'large']
    coco_eval.evaluate()
    coco_eval.accumulate()

    # Extract per-class precision-recall
    # precision shape: (T, R, K, A, M) where A=4 areaRng, M=3 maxDets
    # We want: IoU=0 (only threshold), all area (A=0), maxDets=100 (M=2)
    pr_stats = coco_eval.eval["precision"]
    pr_curves = {}
    aps_per_class = {}

    recall_threshs = np.linspace(0, 1, 101)

    for cls_id in range(3):  # 0,1,2 -> category 1,2,3
        prec_cls = pr_stats[0, :, cls_id, 0, -1]  # IoU=0.5, 'all' area, last maxDets

        # Compute AP as mean of valid precisions
        valid_mask = prec_cls > -1
        ap = float(np.mean(prec_cls[valid_mask])) if np.any(valid_mask) else 0.0
        aps_per_class[cls_id + 1] = ap

        # Make precision monotonically decreasing (envelope)
        prec_smooth = prec_cls.copy()
        for i in range(len(prec_smooth) - 2, -1, -1):
            if prec_smooth[i] < prec_smooth[i + 1]:
                prec_smooth[i] = prec_smooth[i + 1]

        valid = prec_smooth > -1
        pr_curves[cls_id + 1] = (recall_threshs[valid], prec_smooth[valid])

    mAP = float(np.mean(list(aps_per_class.values())))
    return pr_curves, aps_per_class, mAP


def plot_pr_curve(pr_curves, aps_per_class, mAP, save_path):
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for cat_id, (rec, prec) in pr_curves.items():
        name = CLASS_NAMES[cat_id]
        ap_val = aps_per_class[cat_id]
        ax.plot(rec, prec, color=COLORS[name], linewidth=1.8,
                label=f"{name} (AP={ap_val:.3f})")

    # mAP horizontal line
    ax.axhline(y=mAP, color=COLORS["mAP"], linestyle="--", linewidth=1.2,
               label=f"mAP@0.5 = {mAP:.3f}")

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (IoU=0.5)")
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.legend(loc="lower left", edgecolor="0.7")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    fig.savefig(str(save_path))
    plt.close(fig)
    print(f"[OK] PR curve saved to {save_path}")


# =========================== 2. PER-CLASS AP BAR CHART ======================
def extract_per_class_ap(coco_eval):
    """Extract AP@0.5 and AP@0.5:0.95 for each class from COCO evaluator."""
    precision = coco_eval.eval["precision"]  # (T, R, K, A, M)
    # T=10 IoU thresholds (0.5:0.05:0.95)
    # IoU=0.5 is index 0

    ap50 = {}
    ap5095 = {}

    for cls_id in range(3):
        cat_id = cls_id + 1
        # AP@0.5
        prec_iou05 = precision[0, :, cls_id, 0, 2]  # IoU=0.5, all area, 100 dets
        valid = prec_iou05 > -1
        ap50[cat_id] = float(np.mean(prec_iou05[valid])) if np.any(valid) else 0.0

        # AP@0.5:0.95 (mean over all IoU thresholds)
        aps = []
        for t in range(precision.shape[0]):
            p = precision[t, :, cls_id, 0, 2]
            v = p[p > -1]
            if len(v) > 0:
                aps.append(np.mean(v))
        ap5095[cat_id] = float(np.mean(aps)) if aps else 0.0

    return ap50, ap5095


def plot_per_class_ap(ap50, ap5095, save_path):
    names = [CLASS_NAMES[i] for i in range(1, 4)]
    vals_ap50   = [ap50[i] for i in range(1, 4)]
    vals_ap5095 = [ap5095[i] for i in range(1, 4)]

    x = np.arange(len(names))
    width = 0.32

    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x - width/2, vals_ap50, width, label="AP@0.5",
                   color=[COLORS[n] for n in names], edgecolor="white", linewidth=0.6)
    bars2 = ax.bar(x + width/2, vals_ap5095, width, label="AP@0.5:0.95",
                   color=[COLORS[n] for n in names], alpha=0.55,
                   edgecolor="white", linewidth=0.6, hatch="//")

    # Value labels
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}",
                ha="center", va="bottom", fontsize=8.5)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}",
                ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(max(vals_ap50), max(vals_ap5095)) * 1.18)
    ax.set_ylabel("Average Precision")
    ax.set_title("Per-Class Average Precision")
    ax.legend(loc="upper right", edgecolor="0.7")
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    fig.savefig(str(save_path))
    plt.close(fig)
    print(f"[OK] Per-class AP chart saved to {save_path}")


# =========================== 3. DETECTION SHOWCASE ==========================
def draw_detection(image, boxes, labels, scores, threshold=0.5):
    """Draw detection boxes on a PIL image."""
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    color_map = {
        "rbc": (213, 94, 0),       # Okabe-Ito vermillion
        "wbc": (0, 114, 178),      # Okabe-Ito blue
        "platelets": (0, 158, 115), # Okabe-Ito green
    }

    kept = scores >= threshold
    boxes   = boxes[kept]
    labels  = labels[kept]
    scores  = scores[kept]

    for box, label, score in zip(boxes, labels, scores):
        name = CLASS_NAMES.get(int(label), str(int(label)))
        color = color_map.get(name.lower(), (255, 180, 45))
        x1, y1, x2, y2 = [float(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        text = f"{name} {float(score):.2f}"
        bbox = draw.textbbox((x1, max(0, y1 - 16)), text, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((x1, max(0, y1 - 16)), text, fill=(255, 255, 255), font=font)

    return image


def generate_showcase(model, device, save_path, num_show=6):
    data_transform = custom_transforms.Compose([custom_transforms.ToTensor()])
    val_dataset = VOCDataSet(
        str(DATA_ROOT), transforms=data_transform, txt_name="val.txt"
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=0, collate_fn=VOCDataSet.collate_fn,
    )

    # Pick first num_show images
    transform_rgb = transforms.Compose([transforms.ToTensor()])
    rows, cols = 2, 3
    tile_w, tile_h = 420, 320
    padding = 12
    grid_w = cols * tile_w + (cols + 1) * padding
    grid_h = rows * tile_h + (rows + 1) * padding
    grid = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
    grid_draw = ImageDraw.Draw(grid)

    try:
        title_font = ImageFont.truetype("arial.ttf", 11)
    except Exception:
        title_font = ImageFont.load_default()

    count = 0
    with torch.no_grad():
        for images, targets in val_loader:
            if count >= num_show:
                break
            img_tensor = images[0].to(device)
            output = model([img_tensor])[0]

            # Load original image for drawing
            img_id = targets[0]["image_id"].item()
            img_name = val_dataset.xml_list[img_id].split("Annotations")[-1].strip("\\/").replace(".xml", ".jpg")
            img_path = DATA_ROOT / "JPEGImages" / img_name
            # Fallback: try direct path from xml
            if not img_path.exists():
                xml_path = val_dataset.xml_list[img_id]
                import xml.etree.ElementTree as ET
                tree = ET.parse(xml_path)
                root = tree.getroot()
                filename = root.find("filename").text
                img_path = DATA_ROOT / "JPEGImages" / filename

            orig_img = Image.open(img_path).convert("RGB")

            pred_boxes   = output["boxes"].detach().cpu().numpy()
            pred_labels  = output["labels"].detach().cpu().numpy()
            pred_scores  = output["scores"].detach().cpu().numpy()

            vis = draw_detection(orig_img.copy(), pred_boxes, pred_labels, pred_scores, threshold=0.4)
            vis_resized = vis.resize((tile_w, tile_h), Image.LANCZOS)

            r = count // cols
            c = count % cols
            x = padding + c * (tile_w + padding)
            y = padding + r * (tile_h + padding)
            grid.paste(vis_resized, (x, y))
            # Image filename as subtitle
            short_name = Path(img_path).stem[:18]
            grid_draw.text((x + 4, y + tile_h - 14), short_name,
                           fill=(80, 80, 80), font=title_font)
            count += 1

    # Title
    try:
        big_font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        big_font = title_font
    title_img = Image.new("RGB", (grid_w, 30), (255, 255, 255))
    title_draw = ImageDraw.Draw(title_img)
    title_text = "Faster R-CNN Blood Cell Detection Results (conf >= 0.4)"
    title_draw.text((grid_w // 2 - 180, 6), title_text, fill=(30, 30, 30), font=big_font)

    final = Image.new("RGB", (grid_w, grid_h + 30), (255, 255, 255))
    final.paste(title_img, (0, 0))
    final.paste(grid, (0, 30))
    final.save(str(save_path))
    print(f"[OK] Detection showcase saved to {save_path}")


# =========================== MAIN ==========================================
def main():
    print("=" * 70)
    print("  Experiment 2: Faster R-CNN Blood Cell Detection - Evaluation Results")
    print("=" * 70)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    print("\n[1/4] Loading model...")
    model = load_model(device)
    print(f"  Weights loaded from: {WEIGHTS}")

    # Run inference
    print("\n[2/4] Running inference on validation set...")
    results = run_inference(model, device)

    # 1) PR Curve
    print("\n[3/4] Computing PR curves...")
    pr_curves, aps_per_class, mAP = compute_voc_pr_curves(
        results["all_preds"], results["all_gts"]
    )
    plot_pr_curve(pr_curves, aps_per_class, mAP,
                  OUT_DIR / "pr_curve_real.png")

    # 2) Per-class AP
    print("\n  Computing per-class AP...")
    ap50, ap5095 = extract_per_class_ap(results["coco_eval"])
    print(f"  AP@0.5:       RBC={ap50[1]:.4f}  WBC={ap50[2]:.4f}  Platelets={ap50[3]:.4f}")
    print(f"  AP@0.5:0.95:  RBC={ap5095[1]:.4f}  WBC={ap5095[2]:.4f}  Platelets={ap5095[3]:.4f}")
    plot_per_class_ap(ap50, ap5095,
                      OUT_DIR / "per_class_ap_real.png")

    # 3) Detection showcase
    print("\n[4/4] Generating detection showcase...")
    generate_showcase(model, device,
                      OUT_DIR / "detection_showcase_real.png")

    print("\n" + "=" * 70)
    print("  All 3 evaluation figures generated successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
