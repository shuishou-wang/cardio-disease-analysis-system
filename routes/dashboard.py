"""
仪表盘路由模块
功能：系统首页，展示统计数据概览
"""

from flask import Blueprint, render_template, redirect, url_for
from flask_login import login_required
from sqlalchemy import func

from extensions import db
from models.patient import Patient
from models.indicator import ClinicalIndicator
from models.diagnosis import DiseaseDiagnosis
from models.heart_data import HeartRawData

# 创建仪表盘蓝图
dashboard_bp = Blueprint('dashboard', __name__)


@dashboard_bp.route('/')
def index():
    """根路径重定向到仪表盘"""
    return redirect(url_for('dashboard.dashboard'))


@dashboard_bp.route('/dashboard')
@login_required
def dashboard():
    """仪表盘页面 - 展示系统统计数据"""
    # 患者总数
    total_patients = Patient.query.count()

    # 临床指标总数
    total_indicators = ClinicalIndicator.query.count()

    # 诊断记录总数
    total_diagnoses = DiseaseDiagnosis.query.count()

    # 疾病种类数
    disease_types_count = db.session.query(
        func.count(func.distinct(DiseaseDiagnosis.disease_type))
    ).scalar()

    # 最近10位患者
    recent_patients = Patient.query.order_by(
        Patient.created_at.desc()
    ).limit(10).all()

    return render_template('dashboard.html',
                           total_patients=total_patients,
                           total_indicators=total_indicators,
                           total_diagnoses=total_diagnoses,
                           disease_types_count=disease_types_count,
                           recent_patients=recent_patients)
