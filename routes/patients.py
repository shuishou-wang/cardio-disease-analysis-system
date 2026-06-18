"""
患者管理路由模块
功能：患者信息的增删改查、搜索、分页、AJAX接口、数据导出
"""

import io
import csv
from datetime import datetime
from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify, send_file
from flask_login import login_required

from extensions import db
from models.patient import Patient
from models.indicator import ClinicalIndicator
from models.diagnosis import DiseaseDiagnosis
from routes.auth import doctor_required
from services.audit_service import log_operation
from services.validation import validate_patient_data, validate_indicator_data

# 创建患者管理蓝图
patient_bp = Blueprint('patients', __name__)


@patient_bp.route('/')
@login_required
def patient_list():
    """患者列表页面 - 支持搜索和分页"""
    # 获取搜索参数
    name = request.args.get('name', '').strip()
    patient_id = request.args.get('patient_id', '').strip()
    age_min = request.args.get('age_min', '', type=str)
    age_max = request.args.get('age_max', '', type=str)
    disease = request.args.get('disease', '').strip()
    page = request.args.get('page', 1, type=int)
    per_page = 10

    # 构建查询
    query = Patient.query

    if name:
        query = query.filter(Patient.name.like(f'%{name}%'))
    if patient_id:
        try:
            query = query.filter(Patient.id == int(patient_id))
        except ValueError:
            pass
    if age_min:
        try:
            query = query.filter(Patient.age >= int(age_min))
        except ValueError:
            pass
    if age_max:
        try:
            query = query.filter(Patient.age <= int(age_max))
        except ValueError:
            pass
    if disease:
        # 通过疾病诊断表关联查询
        from sqlalchemy import distinct
        patient_ids = db.session.query(DiseaseDiagnosis.patient_id).filter(
            DiseaseDiagnosis.disease_type == disease
        ).subquery()
        query = query.filter(Patient.id.in_(patient_ids))

    # 排序和分页
    pagination = query.order_by(Patient.created_at.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    # 获取每个患者的疾病信息
    patient_ids = [p.id for p in pagination.items]
    diagnoses = {}
    if patient_ids:
        diag_records = DiseaseDiagnosis.query.filter(
            DiseaseDiagnosis.patient_id.in_(patient_ids)
        ).all()
        for d in diag_records:
            if d.patient_id not in diagnoses:
                diagnoses[d.patient_id] = []
            diagnoses[d.patient_id].append(d.disease_type)

    return render_template('patients/list.html',
                           patients=pagination.items,
                           pagination=pagination,
                           name=name,
                           patient_id=patient_id,
                           age_min=age_min,
                           age_max=age_max,
                           disease=disease,
                           diagnoses=diagnoses)


@patient_bp.route('/add', methods=['GET', 'POST'])
@login_required
def add_patient():
    """添加患者"""
    if request.method == 'POST':
        # 获取表单数据
        name = request.form.get('name', '').strip()
        gender = request.form.get('gender', type=int)
        age = request.form.get('age', type=int)
        phone = request.form.get('phone', '').strip()
        admission_date = request.form.get('admission_date', '')

        # 参数验证
        errors = validate_patient_data(request.form.to_dict())
        if errors:
            for err in errors:
                flash(err, 'error')
            return render_template('patients/add.html')

        # 创建患者对象
        patient = Patient(
            name=name,
            gender=gender,
            age=age,
            phone=phone if phone else None,
            admission_date=datetime.strptime(admission_date, '%Y-%m-%d').date() if admission_date else None
        )

        db.session.add(patient)
        db.session.commit()
        log_operation('添加患者', 'patient', patient.id, f'添加患者: {name}')
        flash(f'患者 {name} 添加成功！', 'success')
        return redirect(url_for('patients.patient_list'))

    return render_template('patients/add.html')


@patient_bp.route('/edit/<int:id>', methods=['GET', 'POST'])
@login_required
@doctor_required
def edit_patient(id):
    """编辑患者信息"""
    patient = Patient.query.get_or_404(id)

    if request.method == 'POST':
        # 获取表单数据
        patient.name = request.form.get('name', '').strip()
        patient.gender = request.form.get('gender', type=int)
        patient.age = request.form.get('age', type=int)
        patient.phone = request.form.get('phone', '').strip() or None

        admission_date = request.form.get('admission_date', '')
        patient.admission_date = datetime.strptime(admission_date, '%Y-%m-%d').date() if admission_date else None

        # 参数验证
        if not patient.name or patient.gender is None or patient.age is None:
            flash('请填写必填字段（姓名、性别、年龄）', 'error')
            return render_template('patients/edit.html', patient=patient)

        db.session.commit()
        log_operation('编辑患者', 'patient', patient.id, f'编辑患者: {patient.name}')
        flash(f'患者 {patient.name} 信息更新成功！', 'success')
        return redirect(url_for('patients.patient_list'))

    return render_template('patients/edit.html', patient=patient)


@patient_bp.route('/delete/<int:id>', methods=['POST'])
@login_required
@doctor_required
def delete_patient(id):
    """删除患者（仅医生和管理员）"""
    patient = Patient.query.get_or_404(id)
    name = patient.name

    # 删除关联的指标和诊断记录
    ClinicalIndicator.query.filter_by(patient_id=id).delete()
    DiseaseDiagnosis.query.filter_by(patient_id=id).delete()

    db.session.delete(patient)
    db.session.commit()
    flash(f'患者 {name} 及相关记录已删除', 'success')
    return redirect(url_for('patients.patient_list'))




@patient_bp.route('/detail/<int:id>')
@login_required
def patient_detail(id):
    patient = Patient.query.get_or_404(id)
    indicators = ClinicalIndicator.query.filter_by(patient_id=id).first()
    diagnoses = DiseaseDiagnosis.query.filter_by(patient_id=id).all()
    return render_template('patients/detail.html', patient=patient, indicators=indicators, diagnoses=diagnoses)


@patient_bp.route('/export')
@login_required
def export_patients():
    """导出患者数据为CSV文件"""
    # 获取筛选参数（与列表页一致）
    name = request.args.get('name', '').strip()
    patient_id = request.args.get('patient_id', '').strip()
    age_min = request.args.get('age_min', '', type=str)
    age_max = request.args.get('age_max', '', type=str)
    disease = request.args.get('disease', '').strip()

    query = Patient.query
    if name:
        query = query.filter(Patient.name.like(f'%{name}%'))
    if patient_id:
        query = query.filter(Patient.id == int(patient_id))
    if age_min:
        query = query.filter(Patient.age >= int(age_min))
    if age_max:
        query = query.filter(Patient.age <= int(age_max))
    if disease:
        from sqlalchemy import distinct
        patient_ids = db.session.query(DiseaseDiagnosis.patient_id).filter(
            DiseaseDiagnosis.disease_type == disease
        ).subquery()
        query = query.filter(Patient.id.in_(patient_ids))

    patients = query.order_by(Patient.id.asc()).all()

    # 创建CSV
    output = io.StringIO()
    output.write('﻿')  # BOM for Excel
    writer = csv.writer(output)
    writer.writerow(['患者ID', '姓名', '性别', '年龄', '联系电话', '入院日期', '疾病诊断', '创建时间'])

    # 获取疾病信息
    patient_ids = [p.id for p in patients]
    diagnoses = {}
    if patient_ids:
        diag_records = DiseaseDiagnosis.query.filter(
            DiseaseDiagnosis.patient_id.in_(patient_ids)
        ).all()
        for d in diag_records:
            if d.patient_id not in diagnoses:
                diagnoses[d.patient_id] = []
            diagnoses[d.patient_id].append(d.disease_type)

    for p in patients:
        disease_str = '、'.join(diagnoses.get(p.id, [])) if diagnoses.get(p.id) else '无'
        writer.writerow([
            p.id,
            p.name,
            '男' if p.gender == 1 else '女',
            p.age,
            p.phone or '',
            p.admission_date.strftime('%Y-%m-%d') if p.admission_date else '',
            disease_str,
            p.created_at.strftime('%Y-%m-%d %H:%M') if p.created_at else ''
        ])

    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8-sig')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'患者数据_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )


@patient_bp.route('/api/list')
@login_required
def api_patient_list():
    """患者列表JSON接口（用于AJAX请求）"""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    search = request.args.get('search', '').strip()

    query = Patient.query
    if search:
        query = query.filter(Patient.name.like(f'%{search}%'))

    pagination = query.order_by(Patient.created_at.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    # 构建JSON数据
    patients_data = []
    for p in pagination.items:
        patients_data.append({
            'id': p.id,
            'name': p.name,
            'gender': '男' if p.gender == 1 else '女',
            'age': p.age,
            'phone': p.phone or '',
            'admission_date': p.admission_date.strftime('%Y-%m-%d') if p.admission_date else '',
            'created_at': p.created_at.strftime('%Y-%m-%d %H:%M') if p.created_at else ''
        })

    return jsonify({
        'patients': patients_data,
        'total': pagination.total,
        'page': pagination.page,
        'pages': pagination.pages,
        'has_next': pagination.has_next,
        'has_prev': pagination.has_prev
    })
