# -*- coding: utf-8 -*-
"""
YOLOv3-SPP推理检测脚本 - 对验证集图片进行推理并可视化结果
"""
import sys
import os
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt

# 设置工作目录
WORK_DIR = 'E:/医学系统设计/Test7_yolov3_spp/YOLOv3息肉检测作业_提交版/4_代码'
sys.path.insert(0, WORK_DIR)
os.chdir(WORK_DIR)

from models import Darknet
from build_utils.utils import non_max_suppression, scale_coords, xywh2xyxy

# 配置
CFG_PATH = os.path.join(WORK_DIR, 'cfg/my_yolov3.cfg')
WEIGHTS_PATH = os.path.join(WORK_DIR, 'weights/best.pt')
IMG_DIR = 'E:/医学系统设计/数据集/Intestinal polyps_voc/Intestinal polyps_voc/data/JPEGImages'
OUTPUT_DIR = 'E:/医学系统设计/实训111/实验报告/exp3_YOLO'
IMG_SIZE = 416
CONF_THRES = 0.25
IOU_THRES = 0.45

def letterbox(img, new_shape=416):
    """将图像resize到指定大小并填充灰边"""
    shape = img.shape[:2]  # [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img

def load_model():
    """加载模型"""
    print("Loading model...")
    device = torch.device('cpu')

    # 创建模型
    model = Darknet(CFG_PATH, IMG_SIZE)

    # 加载权重
    state_dict = torch.load(WEIGHTS_PATH, map_location=device)
    if isinstance(state_dict, dict):
        # 如果是checkpoint格式，取出model状态字典
        if 'model' in state_dict:
            sd = state_dict['model']
            if hasattr(sd, 'state_dict'):
                sd = sd.state_dict()
            model.load_state_dict(sd)
        elif 'state_dict' in state_dict:
            model.load_state_dict(state_dict['state_dict'])
        else:
            # 直接就是state_dict
            model.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    return model, device

def detect_image(model, img_path, device):
    """对单张图片进行检测"""
    # 读取图片 - 处理中文路径
    try:
        # 使用numpy读取，支持中文路径
        img0 = np.fromfile(img_path, dtype=np.uint8)
        img0 = cv2.imdecode(img0, cv2.IMREAD_COLOR)
    except:
        img0 = cv2.imread(img_path)

    if img0 is None:
        return None, None, None

    # 预处理
    img = letterbox(img0, IMG_SIZE)
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device).float()
    img /= 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # 推理
    with torch.no_grad():
        pred, _ = model(img)
        pred = non_max_suppression(pred, CONF_THRES, IOU_THRES)

    return pred[0], img0, img.shape[2:]

def draw_boxes(img, detections, img_shape):
    """绘制检测框"""
    if detections is None or len(detections) == 0:
        return img

    # 将坐标缩放回原图尺度
    detections[:, :4] = scale_coords(img_shape, detections[:, :4], img.shape).round()

    # 绘制每个检测框
    for *xyxy, conf, cls in detections:
        x1, y1, x2, y2 = map(int, xyxy)
        label = f'Polyp {conf:.2f}'

        # 绘制框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 绘制标签
        font_scale = 0.6
        thickness = 2
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(img, (x1, y1 - h - 10), (x1 + w, y1), (0, 255, 0), -1)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thickness)

    return img

def main():
    """主函数"""
    # 加载模型
    model, device = load_model()

    # 获取图片列表
    img_files = [f for f in os.listdir(IMG_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))]
    img_files = sorted(img_files)[:6]  # 取前6张

    print(f"Processing {len(img_files)} images...")

    # 创建2x3网格图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for idx, img_file in enumerate(img_files):
        img_path = os.path.join(IMG_DIR, img_file)
        print(f"Processing: {img_file}")

        # 检测
        detections, img0, img_shape = detect_image(model, img_path, device)

        if img0 is not None:
            # 绘制检测框
            result_img = draw_boxes(img0.copy(), detections, img_shape)

            # 转换为RGB用于matplotlib显示
            result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

            # 显示在子图中
            axes[idx].imshow(result_rgb)
            axes[idx].set_title(f'{img_file}', fontsize=10, fontweight='bold')

            # 统计检测数量
            num_detections = len(detections) if detections is not None else 0
            axes[idx].text(10, 30, f'Detections: {num_detections}',
                          color='yellow', fontsize=12, fontweight='bold',
                          bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))
        else:
            axes[idx].text(0.5, 0.5, 'Failed to load', ha='center', va='center')

        axes[idx].axis('off')

    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, 'detection_results.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.savefig(os.path.join(OUTPUT_DIR, 'detection_results.pdf'), bbox_inches='tight')
    print(f"Results saved to: {output_path}")
    plt.close()

if __name__ == '__main__':
    main()
