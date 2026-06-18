"""
疾病诊断管理路由模块
功能：疾病诊断记录的增删改查
"""

from datetime import datetime
from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from extensions import db
from models.diagnosis import DiseaseDiagnosis
from routes.auth import doctor_required
from models.patient import Patient

# 创建疾病诊断蓝图
diagnosis_bp = Blueprint('diagnosis', __name__)


@diagnosis_bp.route('/')
@login_required
def diagnosis_list():
    """疾病诊断列表页面 - 包含患者信息，支持分页"""
    page = request.args.get('page', 1, type=int)
    per_page = 10

    # 联表查询，获取诊断记录及其患者信息
    pagination = db.session.query(DiseaseDiagnosis, Patient).join(
        Patient, DiseaseDiagnosis.patient_id == Patient.id
    ).order_by(DiseaseDiagnosis.id.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    return render_template('diagnosis/list.html',
                           records=pagination.items,
                           pagination=pagination)


@diagnosis_bp.route('/add', methods=['GET', 'POST'])
@login_required
def add_diagnosis():
    """添加疾病诊断记录"""
    # 获取所有患者列表（用于下拉选择）
    patients = Patient.query.order_by(Patient.name).all()

    if request.method == 'POST':
        # 获取表单数据
        patient_id = request.form.get('patient_id', type=int)
        disease_type = request.form.get('disease_type', '').strip()
        diagnosis_date = request.form.get('diagnosis_date', '')
        severity = request.form.get('severity', '').strip()
        treatment_plan = request.form.get('treatment_plan', '').strip()

        # 参数验证
        if not patient_id:
            flash('请选择患者', 'error')
            return render_template('diagnosis/add.html', patients=patients)

        if disease_type not in ('高血压', '冠心病', '心律失常'):
            flash('请选择有效的疾病类型', 'error')
            return render_template('diagnosis/add.html', patients=patients)

        # 创建诊断记录
        diagnosis = DiseaseDiagnosis(
            patient_id=patient_id,
            disease_type=disease_type,
            diagnosis_date=datetime.strptime(diagnosis_date, '%Y-%m-%d').date() if diagnosis_date else None,
            severity=severity if severity else None,
            treatment_plan=treatment_plan if treatment_plan else None
        )

        db.session.add(diagnosis)
        db.session.commit()
        flash('疾病诊断记录添加成功！', 'success')
        return redirect(url_for('diagnosis.diagnosis_list'))

    return render_template('diagnosis/add.html', patients=patients)


@diagnosis_bp.route('/edit/<int:id>', methods=['GET', 'POST'])
@login_required
def edit_diagnosis(id):
    """编辑疾病诊断记录"""
    diagnosis = DiseaseDiagnosis.query.get_or_404(id)
    patients = Patient.query.order_by(Patient.name).all()

    if request.method == 'POST':
        # 更新诊断数据
        diagnosis.patient_id = request.form.get('patient_id', type=int)
        diagnosis.disease_type = request.form.get('disease_type', '').strip()
        diagnosis_date = request.form.get('diagnosis_date', '')
        severity = request.form.get('severity', '').strip()
        treatment_plan = request.form.get('treatment_plan', '').strip()

        diagnosis.diagnosis_date = datetime.strptime(diagnosis_date, '%Y-%m-%d').date() if diagnosis_date else None
        diagnosis.severity = severity if severity else None
        diagnosis.treatment_plan = treatment_plan if treatment_plan else None

        if not diagnosis.patient_id:
            flash('请选择患者', 'error')
            return render_template('diagnosis/edit.html', diagnosis=diagnosis, patients=patients)

        if diagnosis.disease_type not in ('高血压', '冠心病', '心律失常'):
            flash('请选择有效的疾病类型', 'error')
            return render_template('diagnosis/edit.html', diagnosis=diagnosis, patients=patients)

        db.session.commit()
        flash('疾病诊断记录更新成功！', 'success')
        return redirect(url_for('diagnosis.diagnosis_list'))

    return render_template('diagnosis/edit.html', diagnosis=diagnosis, patients=patients)


@diagnosis_bp.route('/delete/<int:id>', methods=['POST'])
@login_required
@doctor_required
def delete_diagnosis(id):
    """删除疾病诊断记录"""
    diagnosis = DiseaseDiagnosis.query.get_or_404(id)
    db.session.delete(diagnosis)
    db.session.commit()
    flash('疾病诊断记录已删除', 'success')
    return redirect(url_for('diagnosis.diagnosis_list'))
