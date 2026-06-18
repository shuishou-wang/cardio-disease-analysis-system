"""
数据导入路由模块
功能：CSV/Excel文件上传导入，内置数据集导入
"""

import os
import csv
from datetime import datetime
from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app
from flask_login import login_required
from werkzeug.utils import secure_filename

from extensions import db
from models.heart_data import HeartRawData
from models.patient import Patient
from models.indicator import ClinicalIndicator
from routes.auth import admin_required

# 创建数据导入蓝图
import_bp = Blueprint('data_import', __name__)

# 允许的文件扩展名
ALLOWED_CSV_EXTENSIONS = {'csv'}
ALLOWED_EXCEL_EXTENSIONS = {'xlsx', 'xls'}


@import_bp.route('/backup')
@login_required
@admin_required
def backup_database():
    """导出数据库为SQL备份文件"""
    import subprocess
    from flask import send_file
    
    config = current_app.config
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_file = f'cardio_db_backup_{timestamp}.sql'
    backup_path = os.path.join(current_app.config.get('UPLOAD_FOLDER', 'data'), backup_file)
    
    try:
        # 使用 mysqldump 导出
        cmd = [
            'mysqldump',
            '-u', config.get('MYSQL_USER', 'root'),
            f'-p{config.get("MYSQL_PASSWORD", "")}',
            config.get('MYSQL_DB', 'cardio_db'),
            '-r', backup_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0 and os.path.exists(backup_path):
            flash(f'数据库备份成功: {backup_file}', 'success')
            return send_file(
                backup_path,
                as_attachment=True,
                download_name=backup_file,
                mimetype='application/sql'
            )
        else:
            flash(f'备份失败: {result.stderr}', 'error')
    except FileNotFoundError:
        # mysqldump 不可用，改用CSV导出
        flash('mysqldump 不可用，改用CSV导出方式', 'warning')
        return export_csv_data()
    except Exception as e:
        flash(f'备份失败: {str(e)}', 'error')
    
    return redirect(url_for('data_import.import_page'))


def export_csv_data():
    """CSV方式导出所有数据"""
    import io
    import csv
    from flask import send_file
    
    output = io.StringIO()
    output.write('﻿')
    
    writer = csv.writer(output)
    writer.writerow(['=== 患者信息 ==='])
    writer.writerow(['ID', '姓名', '性别', '年龄', '电话', '入院日期'])
    for p in Patient.query.all():
        writer.writerow([p.id, p.name, '男' if p.gender==1 else '女', p.age, p.phone or '', p.admission_date or ''])
    
    writer.writerow([])
    writer.writerow(['=== 临床指标 ==='])
    writer.writerow(['ID', '患者ID', '收缩压', '舒张压', '心率', '胆固醇', '血糖', '心电图', '最大心率', '心绞痛', 'ST压低', '吸烟史', '家族史'])
    for c in ClinicalIndicator.query.all():
        writer.writerow([c.id, c.patient_id, c.systolic_bp, c.diastolic_bp, c.heart_rate, c.cholesterol, c.fasting_blood_sugar, c.ecg_result, c.thalach, c.exang, c.oldpeak, c.smoking_history, c.family_history])
    
    output.seek(0)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8-sig')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'cardio_db_backup_{timestamp}.csv'
    )



def allowed_file(filename, allowed_extensions):
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions


@import_bp.route('/')
@login_required
@admin_required
def import_page():
    """数据导入页面"""
    return render_template('data_import.html')


@import_bp.route('/upload-csv', methods=['POST'])
@login_required
@admin_required
def upload_csv():
    """处理CSV文件上传，解析并插入heart_raw_data表"""
    if 'file' not in request.files:
        flash('请选择要上传的文件', 'error')
        return redirect(url_for('data_import.import_page'))

    file = request.files['file']
    if file.filename == '':
        flash('未选择文件', 'error')
        return redirect(url_for('data_import.import_page'))

    if not allowed_file(file.filename, ALLOWED_CSV_EXTENSIONS):
        flash('请上传CSV格式的文件', 'error')
        return redirect(url_for('data_import.import_page'))

    try:
        # 读取CSV内容
        stream = file.stream.read().decode('utf-8')
        reader = csv.DictReader(stream.splitlines())

        count = 0
        for row in reader:
            record = HeartRawData(
                age=int(row.get('age', 0)),
                sex=int(row.get('sex', 0)),
                cp=int(row.get('cp', 0)),
                trestbps=int(row.get('trestbps', 0)),
                chol=int(row.get('chol', 0)),
                fbs=int(row.get('fbs', 0)),
                restecg=int(row.get('restecg', 0)),
                thalach=int(row.get('thalach', 0)),
                exang=int(row.get('exang', 0)),
                oldpeak=float(row.get('oldpeak', 0)),
                slope=int(row.get('slope', 0)) if row.get('slope') else None,
                ca=int(row.get('ca', 0)) if row.get('ca') else None,
                thal=int(row.get('thal', 0)) if row.get('thal') else None,
                target=int(row.get('target', 0)),
                source='csv_upload'
            )
            # 推导疾病标签
            record.hypertension = 1 if record.trestbps and record.trestbps >= 140 else 0
            record.coronary = 1 if (record.cp == 4 or (record.exang == 1 and record.oldpeak and record.oldpeak > 1)) else 0
            record.arrhythmia = 1 if (record.restecg != 0 or (record.thalach and (record.thalach < 100 or record.thalach > 200))) else 0

            db.session.add(record)
            count += 1

        db.session.commit()
        flash(f'CSV文件导入成功，共导入 {count} 条记录', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'CSV文件导入失败：{str(e)}', 'error')

    return redirect(url_for('data_import.import_page'))


@import_bp.route('/upload-excel', methods=['POST'])
@login_required
@admin_required
def upload_excel():
    """处理Excel文件上传，插入patient_info和clinical_indicators表"""
    if 'file' not in request.files:
        flash('请选择要上传的文件', 'error')
        return redirect(url_for('data_import.import_page'))

    file = request.files['file']
    if file.filename == '':
        flash('未选择文件', 'error')
        return redirect(url_for('data_import.import_page'))

    if not allowed_file(file.filename, ALLOWED_EXCEL_EXTENSIONS):
        flash('请上传Excel格式的文件（.xlsx或.xls）', 'error')
        return redirect(url_for('data_import.import_page'))

    try:
        import openpyxl
        wb = openpyxl.load_workbook(file)
        ws = wb.active

        # 读取表头
        headers = [cell.value for cell in ws[1]]

        count = 0
        for row in ws.iter_rows(min_row=2, values_only=True):
            data = dict(zip(headers, row))

            # 创建患者记录
            patient = Patient(
                name=data.get('name', f'患者{count+1}'),
                gender=int(data.get('gender', 0)),
                age=int(data.get('age', 0)),
                phone=str(data.get('phone', '')) if data.get('phone') else None
            )
            db.session.add(patient)
            db.session.flush()  # 获取patient.id

            # 创建临床指标记录
            indicator = ClinicalIndicator(
                patient_id=patient.id,
                systolic_bp=int(data.get('systolic_bp', 0)) if data.get('systolic_bp') else None,
                diastolic_bp=int(data.get('diastolic_bp', 0)) if data.get('diastolic_bp') else None,
                heart_rate=int(data.get('heart_rate', 0)) if data.get('heart_rate') else None,
                cholesterol=float(data.get('cholesterol', 0)) if data.get('cholesterol') else None,
                fasting_blood_sugar=int(data.get('fasting_blood_sugar', 0)) if data.get('fasting_blood_sugar') else None,
                ecg_result=int(data.get('ecg_result', 0)) if data.get('ecg_result') else None,
                thalach=int(data.get('thalach', 0)) if data.get('thalach') else None,
                exang=int(data.get('exang', 0)) if data.get('exang') else None,
                oldpeak=float(data.get('oldpeak', 0)) if data.get('oldpeak') else None,
                smoking_history=int(data.get('smoking_history', 0)) if data.get('smoking_history') else None,
                family_history=int(data.get('family_history', 0)) if data.get('family_history') else None
            )
            db.session.add(indicator)
            count += 1

        db.session.commit()
        flash(f'Excel文件导入成功，共导入 {count} 条患者记录', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Excel文件导入失败：{str(e)}', 'error')

    return redirect(url_for('data_import.import_page'))


@import_bp.route('/import-heart-csv', methods=['POST'])
@login_required
@admin_required
def import_heart_csv():
    """导入内置的heart.csv和UCI数据集到heart_raw_data表"""
    try:
        data_dir = current_app.config.get('UPLOAD_FOLDER', 'data')
        total_count = 0

        # 导入 heart.csv
        heart_file = os.path.join(data_dir, 'heart.csv')
        if os.path.exists(heart_file):
            count = _import_csv_file(heart_file, source='heart')
            total_count += count
            print(f'heart.csv 导入完成，共 {count} 条记录')
        else:
            print(f'未找到 heart.csv 文件，跳过')

        # 导入 UCI Heart Disease Dataset.csv
        uci_file = os.path.join(data_dir, 'UCI Heart Disease Dataset.csv')
        if os.path.exists(uci_file):
            count = _import_csv_file(uci_file, source='uci')
            total_count += count
            print(f'UCI Heart Disease Dataset.csv 导入完成，共 {count} 条记录')
        else:
            print(f'未找到 UCI Heart Disease Dataset.csv 文件，跳过')

        if total_count > 0:
            flash(f'数据集导入成功，共导入 {total_count} 条记录', 'success')
        else:
            flash('未找到可导入的数据集文件，请将heart.csv或UCI Heart Disease Dataset.csv放入data目录', 'warning')

    except Exception as e:
        db.session.rollback()
        flash(f'数据集导入失败：{str(e)}', 'error')

    return redirect(url_for('data_import.import_page'))


def _import_csv_file(filepath, source='heart'):
    """通用CSV文件导入函数"""
    count = 0
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 尝试读取各字段，处理可能的列名差异
            try:
                age = int(row.get('age', 0))
                sex = int(row.get('sex', 0))
                cp = int(row.get('cp', 0))
                trestbps = int(row.get('trestbps', 0))
                chol = int(row.get('chol', 0))
                fbs = int(row.get('fbs', 0))
                restecg = int(row.get('restecg', 0))
                thalach = int(row.get('thalach', 0))
                exang = int(row.get('exang', 0))
                oldpeak = float(row.get('oldpeak', 0))
                slope = int(row.get('slope', 0)) if row.get('slope') else None
                ca = int(row.get('ca', 0)) if row.get('ca') else None
                thal = int(row.get('thal', 0)) if row.get('thal') else None
                target = int(row.get('target', 0))
            except (ValueError, TypeError):
                # 跳过无法解析的行
                continue

            # 推导疾病标签
            hypertension = 1 if trestbps >= 140 else 0
            coronary = 1 if (cp == 4 or (exang == 1 and oldpeak > 1)) else 0
            arrhythmia = 1 if (restecg != 0 or thalach < 100 or thalach > 200) else 0

            record = HeartRawData(
                age=age,
                sex=sex,
                cp=cp,
                trestbps=trestbps,
                chol=chol,
                fbs=fbs,
                restecg=restecg,
                thalach=thalach,
                exang=exang,
                oldpeak=oldpeak,
                slope=slope,
                ca=ca,
                thal=thal,
                target=target,
                hypertension=hypertension,
                coronary=coronary,
                arrhythmia=arrhythmia,
                source=source
            )
            db.session.add(record)
            count += 1

            # 每500条提交一次，避免内存溢出
            if count % 500 == 0:
                db.session.commit()
                print(f'  已导入 {count} 条...')

    # 最终提交
    db.session.commit()
    return count
