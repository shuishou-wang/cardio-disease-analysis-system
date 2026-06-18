"""
临床指标管理路由模块
功能：临床检查指标的增删改查
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from extensions import db
from models.indicator import ClinicalIndicator
from models.patient import Patient
from routes.auth import doctor_required

# 医学指标异常阈值
ALERT_THRESHOLDS = {
    'systolic_bp': {'high': 140, 'low': 90, 'name': '收缩压'},
    'diastolic_bp': {'high': 90, 'low': 60, 'name': '舒张压'},
    'heart_rate': {'high': 100, 'low': 60, 'name': '心率'},
    'cholesterol': {'high': 240, 'low': 0, 'name': '胆固醇'},
}


def check_abnormal_values(indicator):
    """检查指标是否有异常值，返回告警列表"""
    alerts = []
    
    if indicator.systolic_bp and indicator.systolic_bp > ALERT_THRESHOLDS['systolic_bp']['high']:
        alerts.append(f'⚠️ 收缩压偏高({indicator.systolic_bp}mmHg)，建议关注高血压风险')
    if indicator.diastolic_bp and indicator.diastolic_bp > ALERT_THRESHOLDS['diastolic_bp']['high']:
        alerts.append(f'⚠️ 舒张压偏高({indicator.diastolic_bp}mmHg)，建议关注高血压风险')
    if indicator.heart_rate and indicator.heart_rate > ALERT_THRESHOLDS['heart_rate']['high']:
        alerts.append(f'⚠️ 心率偏快({indicator.heart_rate}次/分)，建议关注心律失常')
    if indicator.heart_rate and indicator.heart_rate < ALERT_THRESHOLDS['heart_rate']['low']:
        alerts.append(f'⚠️ 心率偏慢({indicator.heart_rate}次/分)，建议关注')
    if indicator.cholesterol and indicator.cholesterol > ALERT_THRESHOLDS['cholesterol']['high']:
        alerts.append(f'⚠️ 胆固醇偏高({indicator.cholesterol}mg/dL)，建议关注冠心病风险')
    
    return alerts



# 创建临床指标蓝图
indicator_bp = Blueprint('indicators', __name__)


@indicator_bp.route('/')
@login_required
def indicator_list():
    """临床指标列表页面 - 包含患者信息，支持分页"""
    page = request.args.get('page', 1, type=int)
    per_page = 10

    # 联表查询，获取指标及其患者信息
    pagination = db.session.query(ClinicalIndicator, Patient).join(
        Patient, ClinicalIndicator.patient_id == Patient.id
    ).order_by(ClinicalIndicator.id.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    return render_template('indicators/list.html',
                           records=pagination.items,
                           pagination=pagination)


@indicator_bp.route('/add', methods=['GET', 'POST'])
@login_required
def add_indicator():
    """添加临床指标记录"""
    # 获取所有患者列表（用于下拉选择）
    patients = Patient.query.order_by(Patient.name).all()

    if request.method == 'POST':
        # 获取表单数据
        patient_id = request.form.get('patient_id', type=int)
        systolic_bp = request.form.get('systolic_bp', type=int)
        diastolic_bp = request.form.get('diastolic_bp', type=int)
        heart_rate = request.form.get('heart_rate', type=int)
        cholesterol = request.form.get('cholesterol', type=float)
        fasting_blood_sugar = request.form.get('fasting_blood_sugar', type=int)
        ecg_result = request.form.get('ecg_result', type=int)
        thalach = request.form.get('thalach', type=int)
        exang = request.form.get('exang', type=int)
        oldpeak = request.form.get('oldpeak', type=float)
        smoking_history = request.form.get('smoking_history', type=int)
        family_history = request.form.get('family_history', type=int)

        # 参数验证
        if not patient_id:
            flash('请选择患者', 'error')
            return render_template('indicators/add.html', patients=patients)

        # 创建指标记录
        indicator = ClinicalIndicator(
            patient_id=patient_id,
            systolic_bp=systolic_bp,
            diastolic_bp=diastolic_bp,
            heart_rate=heart_rate,
            cholesterol=cholesterol,
            fasting_blood_sugar=fasting_blood_sugar,
            ecg_result=ecg_result,
            thalach=thalach,
            exang=exang,
            oldpeak=oldpeak,
            smoking_history=smoking_history,
            family_history=family_history
        )

        db.session.add(indicator)
        db.session.commit()
        flash('临床指标记录添加成功！', 'success')
        return redirect(url_for('indicators.indicator_list'))

    return render_template('indicators/add.html', patients=patients)


@indicator_bp.route('/edit/<int:id>', methods=['GET', 'POST'])
@login_required
def edit_indicator(id):
    """编辑临床指标记录"""
    indicator = ClinicalIndicator.query.get_or_404(id)
    patients = Patient.query.order_by(Patient.name).all()

    if request.method == 'POST':
        # 更新指标数据
        indicator.patient_id = request.form.get('patient_id', type=int)
        indicator.systolic_bp = request.form.get('systolic_bp', type=int)
        indicator.diastolic_bp = request.form.get('diastolic_bp', type=int)
        indicator.heart_rate = request.form.get('heart_rate', type=int)
        indicator.cholesterol = request.form.get('cholesterol', type=float)
        indicator.fasting_blood_sugar = request.form.get('fasting_blood_sugar', type=int)
        indicator.ecg_result = request.form.get('ecg_result', type=int)
        indicator.thalach = request.form.get('thalach', type=int)
        indicator.exang = request.form.get('exang', type=int)
        indicator.oldpeak = request.form.get('oldpeak', type=float)
        indicator.smoking_history = request.form.get('smoking_history', type=int)
        indicator.family_history = request.form.get('family_history', type=int)

        if not indicator.patient_id:
            flash('请选择患者', 'error')
            return render_template('indicators/edit.html', indicator=indicator, patients=patients)

        db.session.commit()
        flash('临床指标记录更新成功！', 'success')
        return redirect(url_for('indicators.indicator_list'))

    return render_template('indicators/edit.html', indicator=indicator, patients=patients)


@indicator_bp.route('/delete/<int:id>', methods=['POST'])
@login_required
@doctor_required
def delete_indicator(id):
    """删除临床指标记录"""
    indicator = ClinicalIndicator.query.get_or_404(id)
    db.session.delete(indicator)
    db.session.commit()
    flash('临床指标记录已删除', 'success')
    return redirect(url_for('indicators.indicator_list'))
