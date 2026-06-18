# 心内科疾病数据统计与分析系统 — 实施计划

## 项目概览

- **输出目录**: `E:\医学系统设计\实训111\`
- **技术栈**: Flask + MySQL + ECharts + Scikit-learn
- **UI 风格**: 医疗专业风（深蓝 #1a365d + 白色底 + 浅蓝点缀）
- **使用 Skill**: frontend-design, ui-design-brain, taste-skill, web-design-reviewer

## 数据概况

| 数据集 | 记录数 | 字段数 |
|--------|--------|--------|
| heart.csv | 1025 | 14 |
| UCI Heart Disease Dataset.csv | 297 | 14 |

### 疾病推导逻辑（基于 CSV 指标）

| 疾病 | 推导规则 | 预期比例 |
|------|----------|----------|
| 高血压 | trestbps >= 140 | ~31% |
| 冠心病 | cp=4 或 (exang=1 且 oldpeak>1) | ~21% |
| 心律失常 | restecg!=0 或 thalach<100 或 thalach>200 | ~52% |

## 项目结构

```
E:\医学系统设计\实训111\
├── app.py                      # Flask 主应用入口
├── config.py                   # 配置（数据库连接、密钥等）
├── requirements.txt            # Python 依赖
├── init_db.py                  # 数据库初始化脚本
├── import_data.py              # CSV 数据导入脚本
├── train_models.py             # 机器学习模型训练脚本
│
├── models/                     # SQLAlchemy 数据模型
│   ├── __init__.py
│   ├── user.py                 # 用户模型
│   ├── patient.py              # 患者信息模型
│   ├── indicator.py            # 诊疗指标模型
│   ├── diagnosis.py            # 疾病诊断模型
│   └── heart_data.py           # CSV 原始数据模型
│
├── routes/                     # 路由蓝图
│   ├── __init__.py
│   ├── auth.py                 # 登录/注册/权限
│   ├── dashboard.py            # 仪表盘
│   ├── patients.py             # 患者 CRUD
│   ├── indicators.py           # 诊疗指标
│   ├── diagnosis.py            # 疾病诊断
│   ├── analysis.py             # 数据分析 API
│   ├── prediction.py           # ML 预测
│   ├── data_import.py          # CSV/Excel 导入
│   └── users.py                # 用户管理
│
├── services/                   # 业务逻辑
│   ├── __init__.py
│   ├── ml_service.py           # 机器学习服务
│   └── stat_service.py         # 统计分析服务
│
├── templates/                  # Jinja2 HTML 模板
│   ├── base.html               # 基础布局
│   ├── login.html              # 登录页
│   ├── dashboard.html          # 仪表盘
│   ├── patients/               # 患者页面
│   ├── indicators/             # 指标页面
│   ├── diagnosis/              # 诊断页面
│   ├── analysis.html           # 数据分析（ECharts）
│   ├── prediction.html         # 风险预测
│   ├── data_import.html        # 数据导入
│   └── users/                  # 用户管理
│
├── static/
│   ├── css/style.css           # 医疗主题样式
│   ├── js/                     # 前端 JS
│   └── img/                    # 图片资源
│
├── data/                       # CSV 数据文件
│   ├── heart.csv
│   └── UCI Heart Disease Dataset.csv
│
└── ml_models/                  # 训练好的模型
```

## 实施步骤

### 阶段 1: 基础搭建
1. requirements.txt + config.py
2. SQLAlchemy 数据模型（5张表）
3. init_db.py（建库建表 + 默认管理员）

### 阶段 2: 数据层
4. import_data.py（CSV 导入 + 疾病推导）
5. CRUD 路由（patients, indicators, diagnosis）
6. auth 路由（登录/登出/权限）

### 阶段 3: 前端界面
7. base.html（医疗专业风布局）
8. 所有页面模板
9. style.css + app.js

### 阶段 4: 分析可视化
10. analysis API 路由
11. ECharts 图表页面
12. stat_service.py

### 阶段 5: 机器学习
13. train_models.py（3种模型训练）
14. ml_service.py + prediction 页面

### 阶段 6: 完善
15. 数据导入页面
16. 用户管理页面
17. UI 审查优化

## 数据库表结构

### users（用户表）
| 字段 | 类型 | 约束 |
|------|------|------|
| id | INT | PK, AUTO_INCREMENT |
| username | VARCHAR(50) | UNIQUE, NOT NULL |
| password_hash | VARCHAR(255) | NOT NULL |
| role | ENUM('admin','doctor','user') | NOT NULL |
| created_at | DATETIME | DEFAULT NOW() |

### patient_info（患者信息表）
| 字段 | 类型 | 约束 |
|------|------|------|
| id | INT | PK, AUTO_INCREMENT |
| name | VARCHAR(50) | NOT NULL |
| gender | TINYINT | NOT NULL |
| age | INT | NOT NULL |
| phone | VARCHAR(20) | |
| admission_date | DATE | |
| created_at | DATETIME | DEFAULT NOW() |

### clinical_indicators（诊疗指标表）
| 字段 | 类型 | 约束 |
|------|------|------|
| id | INT | PK, AUTO_INCREMENT |
| patient_id | INT | FK |
| systolic_bp | INT | |
| diastolic_bp | INT | |
| heart_rate | INT | |
| cholesterol | FLOAT | |
| fasting_blood_sugar | TINYINT | |
| ecg_result | INT | |
| thalach | INT | |
| exang | TINYINT | |
| oldpeak | FLOAT | |
| smoking_history | TINYINT | |
| family_history | TINYINT | |

### disease_diagnosis（疾病诊断表）
| 字段 | 类型 | 约束 |
|------|------|------|
| id | INT | PK, AUTO_INCREMENT |
| patient_id | INT | FK |
| disease_type | ENUM | NOT NULL |
| diagnosis_date | DATE | |
| severity | ENUM | |
| treatment_plan | TEXT | |

### heart_raw_data（CSV原始数据表）
| 字段 | 类型 | 约束 |
|------|------|------|
| id | INT | PK, AUTO_INCREMENT |
| age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal | 各类型 | |
| target | TINYINT | 原始标签 |
| hypertension | TINYINT | 推导 |
| coronary | TINYINT | 推导 |
| arrhythmia | TINYINT | 推导 |
| source | VARCHAR(50) | 来源 |

## ECharts 可视化规划

| 图表 | 类型 | 展示内容 |
|------|------|----------|
| 疾病分布 | 柱状图 | 3种疾病患病人数 |
| 性别占比 | 饼图 | 男女比例 |
| 年龄分布 | 饼图 | 年龄段分布 |
| 病情程度 | 饼图 | 轻/中/重占比 |
| 指标相关性 | 折线图 | 指标与疾病关系 |
| 血压-年龄 | 散点图 | 相关性分析 |
| 胆固醇分布 | 柱状图 | 分段统计 |

## UI 设计规范

- 主色: #1a365d (深蓝)
- 辅色: #2b6cb0 (中蓝)
- 正常: #38a169 (绿色)
- 异常: #e53e3e (红色)
- 背景: #f7fafc (浅灰白)
- 卡片: #ffffff 白色 + shadow + 圆角8px
- 侧边栏: 深蓝背景
- 字体: "Noto Sans SC" + "JetBrains Mono"
