# -*- coding: utf-8 -*-
"""
从YOLOv3-SPP训练日志绘制训练曲线
"""
import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# 读取训练数据
results_file = 'E:/医学系统设计/Test7_yolov3_spp/YOLOv3息肉检测作业_提交版/4_代码/results20260616-232654.txt'

epochs = []
giou_loss = []
obj_loss = []
cls_loss = []
map50 = []
map5595 = []

with open(results_file, 'r') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        # 解析数据: epoch:0 mp mr map50 map5595 ... loss_giou loss_obj loss_cls total_loss lr
        epoch = int(parts[0].split(':')[1])
        epochs.append(epoch)

        # 根据格式: mp=1, mr=2, map50=3, map5595=4
        map50.append(float(parts[3]))
        map5595.append(float(parts[4]))

        # loss: loss_giou=6, loss_obj=7, loss_cls=8
        giou_loss.append(float(parts[6]))
        obj_loss.append(float(parts[7]))
        cls_loss.append(float(parts[8]))

epochs = np.array(epochs)
giou_loss = np.array(giou_loss)
obj_loss = np.array(obj_loss)
cls_loss = np.array(cls_loss)
map50 = np.array(map50)
map5595 = np.array(map5595)

# 设置绘图风格 - 科研论文规范
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.major.width'] = 1.0
plt.rcParams['ytick.major.width'] = 1.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 左图: Loss曲线
ax1.plot(epochs, giou_loss, 'b-', linewidth=1.5, label='GIoU Loss', marker='o', markersize=3)
ax1.plot(epochs, obj_loss, 'r-', linewidth=1.5, label='Objectness Loss', marker='s', markersize=3)
ax1.plot(epochs, cls_loss, 'g-', linewidth=1.5, label='Classification Loss', marker='^', markersize=3)

ax1.set_xlabel('Epoch', fontsize=13, fontweight='bold')
ax1.set_ylabel('Loss', fontsize=13, fontweight='bold')
ax1.set_title('Training Loss Curves', fontsize=14, fontweight='bold')
ax1.legend(loc='upper right', fontsize=11, frameon=True, edgecolor='black')
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.set_xlim([0, len(epochs)])
ax1.tick_params(direction='in', which='both')
# 四面框架
ax1.spines['top'].set_visible(True)
ax1.spines['right'].set_visible(True)
ax1.spines['bottom'].set_linewidth(1.2)
ax1.spines['left'].set_linewidth(1.2)
ax1.spines['top'].set_linewidth(1.2)
ax1.spines['right'].set_linewidth(1.2)

# 右图: mAP曲线
ax2.plot(epochs, map50, 'b-', linewidth=2.0, label='mAP@0.5', marker='o', markersize=4)
ax2.plot(epochs, map5595, 'r-', linewidth=2.0, label='mAP@0.5:0.95', marker='s', markersize=4)

ax2.set_xlabel('Epoch', fontsize=13, fontweight='bold')
ax2.set_ylabel('mAP', fontsize=13, fontweight='bold')
ax2.set_title('mAP Curves', fontsize=14, fontweight='bold')
ax2.legend(loc='lower right', fontsize=11, frameon=True, edgecolor='black')
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.set_xlim([0, len(epochs)])
ax2.set_ylim([0, max(max(map50), max(map5595)) * 1.1 + 0.01])
ax2.tick_params(direction='in', which='both')
# 四面框架
ax2.spines['top'].set_visible(True)
ax2.spines['right'].set_visible(True)
ax2.spines['bottom'].set_linewidth(1.2)
ax2.spines['left'].set_linewidth(1.2)
ax2.spines['top'].set_linewidth(1.2)
ax2.spines['right'].set_linewidth(1.2)

plt.tight_layout()
plt.savefig('E:/医学系统设计/实训111/实验报告/exp3_YOLO/training_curves_real.png', dpi=300, bbox_inches='tight')
plt.savefig('E:/医学系统设计/实训111/实验报告/exp3_YOLO/training_curves_real.pdf', bbox_inches='tight')
print("训练曲线已保存!")
plt.close()
