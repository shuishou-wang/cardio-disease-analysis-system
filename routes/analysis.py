"""
数据分析路由模块
功能：提供各类统计数据的API接口，用于ECharts可视化
"""

from flask import Blueprint, render_template, jsonify
from flask_login import login_required
from sqlalchemy import func, case

from extensions import db
from models.heart_data import HeartRawData
from models.diagnosis import DiseaseDiagnosis

# 创建数据分析蓝图
analysis_bp = Blueprint('analysis', __name__)


@analysis_bp.route('/')
@login_required
def analysis_page():
    """数据分析页面"""
    return render_template('analysis.html')


@analysis_bp.route('/api/disease-distribution')
@login_required
def disease_distribution():
    """疾病分布统计 - 从heart_raw_data统计target分布"""
    # 统计患病和未患病人数
    stats = db.session.query(
        HeartRawData.target,
        func.count(HeartRawData.id)
    ).group_by(HeartRawData.target).all()

    result = {
        'labels': ['健康', '患病'],
        'values': [0, 0]
    }
    for target, count in stats:
        if target == 0:
            result['values'][0] = count
        elif target == 1:
            result['values'][1] = count

    return jsonify(result)


@analysis_bp.route('/api/gender-distribution')
@login_required
def gender_distribution():
    """性别分布统计"""
    stats = db.session.query(
        HeartRawData.sex,
        func.count(HeartRawData.id)
    ).group_by(HeartRawData.sex).all()

    result = {
        'labels': ['女性', '男性'],
        'values': [0, 0]
    }
    for sex, count in stats:
        if sex == 0:
            result['values'][0] = count
        elif sex == 1:
            result['values'][1] = count

    return jsonify(result)


@analysis_bp.route('/api/age-distribution')
@login_required
def age_distribution():
    """年龄分布统计 - 按年龄分组"""
    # 使用case语句进行分组统计
    stats = db.session.query(
        case(
            (HeartRawData.age <= 30, '0-30岁'),
            (HeartRawData.age <= 40, '31-40岁'),
            (HeartRawData.age <= 50, '41-50岁'),
            (HeartRawData.age <= 60, '51-60岁'),
            else_='60岁以上'
        ).label('age_group'),
        func.count(HeartRawData.id)
    ).group_by('age_group').all()

    # 按固定顺序排列
    order = ['0-30岁', '31-40岁', '41-50岁', '51-60岁', '60岁以上']
    stats_dict = {group: count for group, count in stats}

    result = {
        'labels': order,
        'values': [stats_dict.get(g, 0) for g in order]
    }

    return jsonify(result)


@analysis_bp.route('/api/severity-distribution')
@login_required
def severity_distribution():
    """疾病严重程度分布统计"""
    stats = db.session.query(
        DiseaseDiagnosis.severity,
        func.count(DiseaseDiagnosis.id)
    ).group_by(DiseaseDiagnosis.severity).all()

    result = {
        'labels': [],
        'values': []
    }
    for severity, count in stats:
        result['labels'].append(severity if severity else '未分级')
        result['values'].append(count)

    return jsonify(result)


@analysis_bp.route('/api/correlation/<indicator>')
@login_required
def correlation_data(indicator):
    """指标与目标的相关性数据"""
    # 支持的指标字段映射
    indicator_map = {
        'age': HeartRawData.age,
        'trestbps': HeartRawData.trestbps,
        'chol': HeartRawData.chol,
        'thalach': HeartRawData.thalach,
        'oldpeak': HeartRawData.oldpeak,
        'heart_rate': HeartRawData.thalach,
        'cholesterol': HeartRawData.chol,
        'systolic_bp': HeartRawData.trestbps
    }

    if indicator not in indicator_map:
        return jsonify({'error': '不支持的指标类型'}), 400

    field = indicator_map[indicator]

    # 获取数据
    records = db.session.query(field, HeartRawData.target).filter(
        field.isnot(None)
    ).all()

    healthy = [float(val) for val, t in records if t == 0]
    sick = [float(val) for val, t in records if t == 1]

    result = {
        'indicator': indicator,
        'healthy': healthy,
        'sick': sick
    }

    return jsonify(result)


@analysis_bp.route('/api/bp-age')
@login_required
def bp_age_scatter():
    """血压与年龄的散点图数据"""
    records = db.session.query(
        HeartRawData.age,
        HeartRawData.trestbps,
        HeartRawData.target
    ).filter(
        HeartRawData.trestbps.isnot(None)
    ).all()

    healthy = [{'x': age, 'y': bp} for age, bp, t in records if t == 0]
    sick = [{'x': age, 'y': bp} for age, bp, t in records if t == 1]

    result = {
        'healthy': healthy,
        'sick': sick
    }

    return jsonify(result)


@analysis_bp.route('/api/cholesterol-distribution')
@login_required
def cholesterol_distribution():
    """胆固醇分布统计"""
    records = db.session.query(HeartRawData.chol).filter(
        HeartRawData.chol.isnot(None)
    ).all()

    # 按范围分组
    ranges = {
        '低(<200)': 0,
        '正常(200-240)': 0,
        '高(>240)': 0
    }
    for (chol,) in records:
        if chol < 200:
            ranges['低(<200)'] += 1
        elif chol <= 240:
            ranges['正常(200-240)'] += 1
        else:
            ranges['高(>240)'] += 1

    result = {
        'labels': list(ranges.keys()),
        'values': list(ranges.values())
    }

    return jsonify(result)
