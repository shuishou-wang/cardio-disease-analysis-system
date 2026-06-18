"""
心脏疾病机器学习模型训练脚本
功能：加载数据、训练3种模型（逻辑回归、决策树、随机森林）、保存模型和评估指标
用法：python train_models.py
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib


# ==================== 配置 ====================

# 基础目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据文件路径
DATA_DIR = os.path.join(BASE_DIR, 'data')
HEART_CSV = os.path.join(DATA_DIR, 'heart.csv')
UCI_CSV = os.path.join(DATA_DIR, 'UCI Heart Disease Dataset.csv')

# 模型输出目录
MODELS_DIR = os.path.join(BASE_DIR, 'ml_models')

# 特征列
FEATURE_COLS = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

# 训练参数
TEST_SIZE = 0.2
RANDOM_STATE = 42


# ==================== 数据加载与预处理 ====================

def load_and_combine_data():
    """加载并合并两个数据集"""
    dfs = []

    # 加载 heart.csv
    if os.path.exists(HEART_CSV):
        df1 = pd.read_csv(HEART_CSV)
        print(f"[数据] 已加载 heart.csv: {len(df1)} 条记录")
        dfs.append(df1)
    else:
        print(f"[警告] 文件不存在: {HEART_CSV}")

    # 加载 UCI Heart Disease Dataset.csv
    if os.path.exists(UCI_CSV):
        df2 = pd.read_csv(UCI_CSV)
        print(f"[数据] 已加载 UCI Heart Disease Dataset.csv: {len(df2)} 条记录")
        dfs.append(df2)
    else:
        print(f"[警告] 文件不存在: {UCI_CSV}")

    if not dfs:
        raise FileNotFoundError("未找到任何数据文件，请确保 data/ 目录下有 heart.csv 或 UCI Heart Disease Dataset.csv")

    # 合并数据集
    combined = pd.concat(dfs, ignore_index=True)
    print(f"[数据] 合并后总记录数: {len(combined)}")

    # 确保特征列存在，缺失列用0填充
    for col in FEATURE_COLS:
        if col not in combined.columns:
            print(f"[警告] 缺少特征列 '{col}'，已用0填充")
            combined[col] = 0

    # 缺失值处理
    print("[预处理] 缺失值检查:")
    missing_before = combined[FEATURE_COLS].isnull().sum().sum()
    print(f"  缺失值总数: {missing_before}")

    if missing_before > 0:
        # 数值型特征用中位数填充
        for col in FEATURE_COLS:
            if combined[col].isnull().any():
                median_val = combined[col].median()
                fill_count = combined[col].isnull().sum()
                combined[col].fillna(median_val, inplace=True)
                print(f"  '{col}' 缺失 {fill_count} 条，已用中位数 {median_val:.2f} 填充")
        print(f"[预处理] 缺失值填充完成")
    else:
        print(f"  无缺失值，无需填充")

    return combined


def derive_labels(df):
    """
    根据规则生成3种疾病标签

    规则说明：
    - hypertension（高血压）: trestbps >= 140
    - coronary（冠心病）: cp==4 或 (exang==1 且 oldpeak>1)
    - arrhythmia（心律失常）: restecg!=0 或 thalach<100 或 thalach>200
    """
    df = df.copy()

    df['hypertension'] = (df['trestbps'] >= 140).astype(int)
    df['coronary'] = ((df['cp'] == 4) | ((df['exang'] == 1) & (df['oldpeak'] > 1))).astype(int)
    df['arrhythmia'] = ((df['restecg'] != 0) | (df['thalach'] < 100) | (df['thalach'] > 200)).astype(int)

    # 打印标签分布
    for label in ['hypertension', 'coronary', 'arrhythmia']:
        pos_count = df[label].sum()
        neg_count = len(df) - pos_count
        print(f"[标签] {label}: 阳性={pos_count}, 阴性={neg_count}, 阳性率={pos_count/len(df)*100:.1f}%")

    return df


# ==================== 模型训练 ====================

def train_single_model(model, X_train, X_test, y_train, y_test):
    """训练单个模型并返回评估指标"""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        'accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
        'precision': round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        'f1_score': round(float(f1_score(y_test, y_pred, zero_division=0)), 4)
    }
    return model, metrics


def train_disease_models(df, disease_label, feature_cols=None):
    """
    为指定疾病训练3种模型

    返回：
        dict: 包含各模型的评估指标
    """
    print(f"\n{'='*50}")
    print(f"[训练] 开始训练 {disease_label} 相关模型...")
    print(f"{'='*50}")

    # 准备特征和标签
    cols = feature_cols if feature_cols else FEATURE_COLS
    X = df[cols].values
    y = df[disease_label].values

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"[划分] 训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")

    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 保存scaler
    scaler_path = os.path.join(MODELS_DIR, f'scaler_{disease_label}.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"[保存] Scaler -> {scaler_path}")

    # 定义模型
    models_config = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        'decision_tree': DecisionTreeClassifier(random_state=RANDOM_STATE),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    }

    all_metrics = {}

    for model_name, model in models_config.items():
        print(f"\n  [模型] 训练 {model_name}...")

        trained_model, metrics = train_single_model(
            model, X_train_scaled, X_test_scaled, y_train, y_test
        )

        # 保存模型
        model_path = os.path.join(MODELS_DIR, f'{model_name}_{disease_label}.pkl')
        joblib.dump(trained_model, model_path)
        print(f"  [保存] 模型 -> {model_path}")
        print(f"  [指标] 准确率={metrics['accuracy']}, 精确率={metrics['precision']}, 召回率={metrics['recall']}, F1={metrics['f1_score']}")

        all_metrics[model_name] = metrics

    return all_metrics


# ==================== 主流程 ====================

def main():
    """主训练流程"""
    print("=" * 60)
    print("    心脏疾病机器学习模型训练脚本")
    print("=" * 60)

    # 创建模型输出目录
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"[配置] 模型输出目录: {MODELS_DIR}")

    # 1. 加载数据
    print("\n[步骤 1/4] 加载数据...")
    df = load_and_combine_data()

    # 2. 生成疾病标签
    print("\n[步骤 2/4] 生成疾病标签...")
    df = derive_labels(df)

    # 3. 训练模型
    print("\n[步骤 3/4] 训练模型...")
    all_metrics = {}

    # 使用原始target标签（0=健康, 1=患病）训练，避免数据泄漏
    # 同时保留3种疾病标签用于展示
    all_metrics['heart_disease'] = train_disease_models(df, 'target')
    
    # 为3种疾病分别训练（使用不同特征子集避免泄漏）
    # 高血压：排除trestbps相关特征
    hypertension_features = [c for c in FEATURE_COLS if c not in ['trestbps']]
    all_metrics['hypertension'] = train_disease_models(df, 'hypertension', feature_cols=hypertension_features)
    
    # 冠心病：排除cp、exang、oldpeak
    coronary_features = [c for c in FEATURE_COLS if c not in ['cp', 'exang', 'oldpeak']]
    all_metrics['coronary'] = train_disease_models(df, 'coronary', feature_cols=coronary_features)
    
    # 心律失常：排除restecg、thalach
    arrhythmia_features = [c for c in FEATURE_COLS if c not in ['restecg', 'thalach']]
    all_metrics['arrhythmia'] = train_disease_models(df, 'arrhythmia', feature_cols=arrhythmia_features)

    # 4. 保存评估指标
    print("\n[步骤 4/4] 保存评估指标...")
    metrics_path = os.path.join(MODELS_DIR, 'model_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"[保存] 评估指标 -> {metrics_path}")

    # 打印结果汇总
    print("\n" + "=" * 60)
    print("    训练完成 - 结果汇总")
    print("=" * 60)

    for disease, models in all_metrics.items():
        print(f"\n  [{disease}]")
        for model_name, metrics in models.items():
            print(f"    {model_name:25s} | 准确率={metrics['accuracy']:.4f} | 精确率={metrics['precision']:.4f} | 召回率={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f}")

    # 列出生成的文件
    print(f"\n[完成] 所有模型文件已保存至: {MODELS_DIR}")
    saved_files = sorted(os.listdir(MODELS_DIR))
    for fname in saved_files:
        fpath = os.path.join(MODELS_DIR, fname)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  - {fname} ({size_kb:.1f} KB)")

    print("\n训练脚本执行完毕！")


if __name__ == '__main__':
    main()
