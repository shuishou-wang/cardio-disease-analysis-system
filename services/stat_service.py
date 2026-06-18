"""
统计服务模块
功能：为数据分析API提供数据查询和格式化函数
"""

from sqlalchemy import func, case
from extensions import db
from models.heart_data import HeartRawData
from models.patient import Patient
from models.diagnosis import DiseaseDiagnosis
from models.indicator import ClinicalIndicator


def get_disease_distribution():
    """获取疾病分布统计（基于heart_raw_data的target字段）"""
    stats = db.session.query(
        HeartRawData.target,
        func.count(HeartRawData.id)
    ).group_by(HeartRawData.target).all()

    labels = ['健康', '患病']
    values = [0, 0]
    for target, count in stats:
        if target == 0:
            values[0] = count
        elif target == 1:
            values[1] = count

    return {'labels': labels, 'values': values}


def get_gender_distribution():
    """获取性别分布统计"""
    stats = db.session.query(
        HeartRawData.sex,
        func.count(HeartRawData.id)
    ).group_by(HeartRawData.sex).all()

    labels = ['女性', '男性']
    values = [0, 0]
    for sex, count in stats:
        if sex == 0:
            values[0] = count
        elif sex == 1:
            values[1] = count

    return {'labels': labels, 'values': values}


def get_age_distribution():
    """获取年龄分布统计"""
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

    order = ['0-30岁', '31-40岁', '41-50岁', '51-60岁', '60岁以上']
    stats_dict = {group: count for group, count in stats}

    return {
        'labels': order,
        'values': [stats_dict.get(g, 0) for g in order]
    }


def get_severity_distribution():
    """获取疾病严重程度分布统计"""
    stats = db.session.query(
        DiseaseDiagnosis.severity,
        func.count(DiseaseDiagnosis.id)
    ).group_by(DiseaseDiagnosis.severity).all()

    labels = []
    values = []
    for severity, count in stats:
        labels.append(severity if severity else '未分级')
        values.append(count)

    return {'labels': labels, 'values': values}


def get_correlation_data(indicator_name):
    """获取指标与目标的相关性数据"""
    indicator_map = {
        'age': HeartRawData.age,
        'trestbps': HeartRawData.trestbps,
        'chol': HeartRawData.chol,
        'thalach': HeartRawData.thalach,
        'oldpeak': HeartRawData.oldpeak
    }

    if indicator_name not in indicator_map:
        return None

    field = indicator_map[indicator_name]
    records = db.session.query(field, HeartRawData.target).filter(
        field.isnot(None)
    ).all()

    healthy = [float(val) for val, t in records if t == 0]
    sick = [float(val) for val, t in records if t == 1]

    return {
        'indicator': indicator_name,
        'healthy': healthy,
        'sick': sick
    }


def get_bp_age_scatter():
    """获取血压与年龄的散点图数据"""
    records = db.session.query(
        HeartRawData.age,
        HeartRawData.trestbps,
        HeartRawData.target
    ).filter(
        HeartRawData.trestbps.isnot(None)
    ).all()

    healthy = [{'x': age, 'y': bp} for age, bp, t in records if t == 0]
    sick = [{'x': age, 'y': bp} for age, bp, t in records if t == 1]

    return {'healthy': healthy, 'sick': sick}


def get_cholesterol_distribution():
    """获取胆固醇分布统计"""
    records = db.session.query(HeartRawData.chol).filter(
        HeartRawData.chol.isnot(None)
    ).all()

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

    return {
        'labels': list(ranges.keys()),
        'values': list(ranges.values())
    }


def get_dashboard_stats():
    """获取仪表盘统计数据"""
    total_patients = Patient.query.count()
    total_indicators = ClinicalIndicator.query.count()
    total_diagnoses = DiseaseDiagnosis.query.count()

    disease_distribution = db.session.query(
        DiseaseDiagnosis.disease_type,
        func.count(DiseaseDiagnosis.id)
    ).group_by(DiseaseDiagnosis.disease_type).all()

    disease_stats = {disease: count for disease, count in disease_distribution}

    return {
        'total_patients': total_patients,
        'total_indicators': total_indicators,
        'total_diagnoses': total_diagnoses,
        'disease_stats': disease_stats
    }
