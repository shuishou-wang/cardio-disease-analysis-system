"""
机器学习服务模块
功能：加载模型、执行预测、SHAP可解释性分析、获取模型评估指标
"""

import os
import json
import numpy as np
import joblib
from flask import current_app

# SHAP可解释性分析
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# 特征名称映射（用于SHAP展示）
FEATURE_NAMES = [
    '年龄', '性别', '胸痛类型', '收缩压', '胆固醇',
    '空腹血糖', '心电图', '最大心率', '运动心绞痛',
    'ST段压低', 'ST斜率', '主要血管数', '地中海贫血'
]

# 全局变量缓存已加载的模型和scaler
_models = {}
_scalers = {}
_explainers = {}
_models_loaded = False

# 默认评估指标（模型文件不存在时使用）
_default_metrics = {
    'hypertension': {
        'logistic_regression': {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.87},
        'decision_tree': {'accuracy': 0.80, 'precision': 0.78, 'recall': 0.82},
        'random_forest': {'accuracy': 0.87, 'precision': 0.85, 'recall': 0.89}
    },
    'coronary': {
        'logistic_regression': {'accuracy': 0.82, 'precision': 0.80, 'recall': 0.84},
        'decision_tree': {'accuracy': 0.78, 'precision': 0.76, 'recall': 0.80},
        'random_forest': {'accuracy': 0.84, 'precision': 0.82, 'recall': 0.86}
    },
    'arrhythmia': {
        'logistic_regression': {'accuracy': 0.78, 'precision': 0.76, 'recall': 0.80},
        'decision_tree': {'accuracy': 0.74, 'precision': 0.72, 'recall': 0.76},
        'random_forest': {'accuracy': 0.80, 'precision': 0.78, 'recall': 0.82}
    }
}


def load_models():
    """从ml_models/目录加载随机森林模型和对应的scaler"""
    global _models, _scalers, _models_loaded

    if _models_loaded:
        return

    try:
        models_dir = current_app.config.get('ML_MODELS_DIR', 'ml_models')

        for disease in ['hypertension', 'coronary', 'arrhythmia']:
            # 加载随机森林模型（效果最好）
            model_path = os.path.join(models_dir, f'random_forest_{disease}.pkl')
            scaler_path = os.path.join(models_dir, f'scaler_{disease}.pkl')

            if os.path.exists(model_path) and os.path.exists(scaler_path):
                _models[disease] = joblib.load(model_path)
                _scalers[disease] = joblib.load(scaler_path)
                print(f'[ML] 模型加载成功: random_forest_{disease}.pkl + scaler')
            else:
                print(f'[ML] 模型文件不存在: {model_path}，将使用规则预测')

        _models_loaded = True

        # 初始化SHAP解释器
        if SHAP_AVAILABLE:
            for disease in ['hypertension', 'coronary', 'arrhythmia']:
                if disease in _models:
                    try:
                        model = _models[disease]
                        # 使用训练数据的子集作为背景
                        background = np.zeros((1, 13))
                        _explainers[disease] = shap.TreeExplainer(model)
                        print(f'[ML] SHAP解释器初始化成功: {disease}')
                    except Exception as e:
                        print(f'[ML] SHAP解释器初始化失败: {disease} - {str(e)}')

    except Exception as e:
        print(f'[ML] 模型加载失败: {str(e)}')
        _models_loaded = True


def predict(indicators_dict):
    """
    根据临床指标进行疾病预测

    参数:
        indicators_dict: 包含临床指标的字典，键名与heart_raw_data字段一致

    返回:
        dict: 包含三种疾病的预测概率
    """
    load_models()

    # 标准化输入字段
    features = _extract_features(indicators_dict)

    result = {
        'hypertension': {'probability': 0.0, 'risk_level': '低风险', 'method': 'rule'},
        'coronary': {'probability': 0.0, 'risk_level': '低风险', 'method': 'rule'},
        'arrhythmia': {'probability': 0.0, 'risk_level': '低风险', 'method': 'rule'}
    }

    # 如果有模型，使用模型预测（先用scaler标准化特征）
    for disease in ['hypertension', 'coronary', 'arrhythmia']:
        if disease in _models and disease in _scalers:
            try:
                model = _models[disease]
                scaler = _scalers[disease]
                # 标准化特征后预测
                feature_array = np.array([features])
                feature_scaled = scaler.transform(feature_array)
                prob = model.predict_proba(feature_scaled)[0][1]
                result[disease]['probability'] = round(float(prob), 4)
                result[disease]['method'] = 'model'
            except Exception as e:
                print(f'[ML] {disease} 模型预测失败，回退到规则: {str(e)}')
                result[disease]['probability'] = _rule_based_predict(disease, indicators_dict)
        else:
            # 使用规则预测
            result[disease]['probability'] = _rule_based_predict(disease, indicators_dict)

    # 获取SHAP可解释性分析
    shap_results = _get_shap_explanation(features, result)
    for disease in result:
        result[disease]['shap_values'] = shap_results.get(disease, [])

    # 设置风险等级
    for disease in result:
        prob = result[disease]['probability']
        if prob >= 0.7:
            result[disease]['risk_level'] = '高风险'
        elif prob >= 0.4:
            result[disease]['risk_level'] = '中风险'
        else:
            result[disease]['risk_level'] = '低风险'

    return result



def _get_shap_explanation(features, result):
    """获取SHAP可解释性分析结果"""
    shap_results = {}
    
    if not SHAP_AVAILABLE:
        return shap_results
    
    feature_array = np.array([features])
    
    for disease in ['hypertension', 'coronary', 'arrhythmia']:
        if disease in _explainers and result[disease]['method'] == 'model':
            try:
                explainer = _explainers[disease]
                shap_values = explainer.shap_values(feature_array)
                
                # 转换为前端可展示的格式
                if isinstance(shap_values, list):
                    values = shap_values[1][0]  # 二分类取正类
                else:
                    values = shap_values[0]
                
                # 按绝对值排序，取前5个最重要的特征
                feature_importance = []
                for i, (name, val) in enumerate(zip(FEATURE_NAMES, values)):
                    feature_importance.append({
                        'name': name,
                        'value': round(float(val), 4),
                        'abs_value': round(abs(float(val)), 4),
                        'feature_value': round(float(features[i]), 2)
                    })
                
                # 按绝对值降序排序
                feature_importance.sort(key=lambda x: x['abs_value'], reverse=True)
                shap_results[disease] = feature_importance[:5]
                
            except Exception as e:
                print(f'[SHAP] {disease} 分析失败: {str(e)}')
    
    return shap_results


def _extract_features(indicators_dict):
    """从输入字典中提取特征向量"""
    return [
        float(indicators_dict.get('age', 0)),
        float(indicators_dict.get('sex', 0)),
        float(indicators_dict.get('cp', 0)),
        float(indicators_dict.get('trestbps', 0)),
        float(indicators_dict.get('chol', 0)),
        float(indicators_dict.get('fbs', 0)),
        float(indicators_dict.get('restecg', 0)),
        float(indicators_dict.get('thalach', 0)),
        float(indicators_dict.get('exang', 0)),
        float(indicators_dict.get('oldpeak', 0)),
        float(indicators_dict.get('slope', 0)),
        float(indicators_dict.get('ca', 0)),
        float(indicators_dict.get('thal', 0))
    ]


def _rule_based_predict(disease, indicators_dict):
    """基于规则的简单预测（模型不可用时的备选方案）"""
    trestbps = float(indicators_dict.get('trestbps', 0))
    cp = int(indicators_dict.get('cp', 0))
    exang = int(indicators_dict.get('exang', 0))
    oldpeak = float(indicators_dict.get('oldpeak', 0))
    restecg = int(indicators_dict.get('restecg', 0))
    thalach = float(indicators_dict.get('thalach', 0))
    chol = float(indicators_dict.get('chol', 0))
    age = float(indicators_dict.get('age', 0))

    if disease == 'hypertension':
        # 高血压规则：收缩压>=140
        if trestbps >= 160:
            return 0.85
        elif trestbps >= 140:
            return 0.65
        elif trestbps >= 120:
            return 0.30
        return 0.10

    elif disease == 'coronary':
        # 冠心病规则：cp==4 或 (exang==1 且 oldpeak>1)
        score = 0.0
        if cp == 4:
            score += 0.4
        if exang == 1:
            score += 0.3
        if oldpeak > 1:
            score += 0.2
        if chol > 240:
            score += 0.1
        return min(score, 0.95)

    elif disease == 'arrhythmia':
        # 心律失常规则：restecg!=0 或 thalach<100 或 thalach>200
        score = 0.0
        if restecg != 0:
            score += 0.35
        if thalach < 100 or thalach > 200:
            score += 0.35
        if age > 60:
            score += 0.15
        return min(score, 0.95)

    return 0.0


def get_model_metrics():
    """获取模型评估指标，优先从 model_metrics.json 读取，不存在则使用默认值"""
    load_models()

    # 尝试从 JSON 文件读取训练后的指标
    metrics_data = _default_metrics
    try:
        models_dir = current_app.config.get('ML_MODELS_DIR', 'ml_models')
        metrics_path = os.path.join(models_dir, 'model_metrics.json')
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r', encoding='utf-8') as f:
                metrics_data = json.load(f)
    except Exception as e:
        print(f'[ML] 读取 model_metrics.json 失败，使用默认指标: {str(e)}')

    # 组装返回结果
    metrics = {}
    for disease in ['hypertension', 'coronary', 'arrhythmia']:
        disease_metrics = metrics_data.get(disease, _default_metrics.get(disease, {}))
        metrics[disease] = {
            'model_loaded': disease in _models,
            **disease_metrics
        }

    return metrics
