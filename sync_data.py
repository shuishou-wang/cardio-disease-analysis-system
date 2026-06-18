"""
数据同步脚本
功能：将 heart_raw_data 表的数据同步到 patient_info, clinical_indicators, disease_diagnosis 表
使用方法：python sync_data.py
"""

import random
from datetime import date, timedelta
from app import create_app
from extensions import db
from models.heart_data import HeartRawData
from models.patient import Patient
from models.indicator import ClinicalIndicator
from models.diagnosis import DiseaseDiagnosis


def generate_phone():
    """生成随机手机号"""
    return f"1{random.choice(['38', '39', '58', '59', '86', '87'])}{random.randint(10000000, 99999999)}"


def sync_data():
    """同步数据到各个表"""
    app = create_app()

    with app.app_context():
        # 检查是否已有数据
        existing_patients = Patient.query.count()
        if existing_patients > 0:
            print(f"  数据库已有 {existing_patients} 条患者记录，跳过同步")
            return

        # 获取所有原始数据
        records = HeartRawData.query.all()
        total = len(records)
        print(f"  共找到 {total} 条原始数据")

        for i, record in enumerate(records):
            # 1. 创建患者记录
            patient = Patient(
                name=f"患者{i+1:04d}",
                gender=record.sex,
                age=record.age,
                phone=generate_phone(),
                admission_date=date.today() - timedelta(days=random.randint(1, 365))
            )
            db.session.add(patient)
            db.session.flush()  # 获取ID

            # 2. 创建临床指标记录
            indicator = ClinicalIndicator(
                patient_id=patient.id,
                systolic_bp=record.trestbps,
                diastolic_bp=record.trestbps - random.randint(30, 50),
                heart_rate=record.thalach,
                cholesterol=record.chol,
                fasting_blood_sugar=record.fbs,
                ecg_result=record.restecg,
                thalach=record.thalach,
                exang=record.exang,
                oldpeak=record.oldpeak,
                smoking_history=random.choice([0, 1]),
                family_history=random.choice([0, 1])
            )
            db.session.add(indicator)

            # 3. 创建疾病诊断记录（根据推导的标签）
            diseases = []
            if record.hypertension:
                diseases.append('高血压')
            if record.coronary:
                diseases.append('冠心病')
            if record.arrhythmia:
                diseases.append('心律失常')

            # 如果没有诊断但target=1，添加一个默认诊断
            if not diseases and record.target == 1:
                diseases = ['高血压']

            for disease in diseases:
                diagnosis = DiseaseDiagnosis(
                    patient_id=patient.id,
                    disease_type=disease,
                    diagnosis_date=date.today() - timedelta(days=random.randint(1, 365)),
                    severity=random.choice(['轻度', '中度', '重度']),
                    treatment_plan=f"针对{disease}的标准治疗方案"
                )
                db.session.add(diagnosis)

            # 每100条提交一次
            if (i + 1) % 100 == 0:
                db.session.commit()
                print(f"    已同步 {i+1}/{total} 条...")

        # 最终提交
        db.session.commit()

        # 统计结果
        print("\n" + "=" * 60)
        print(f"  同步完成！")
        print(f"  - 患者记录: {Patient.query.count()} 条")
        print(f"  - 临床指标: {ClinicalIndicator.query.count()} 条")
        print(f"  - 诊断记录: {DiseaseDiagnosis.query.count()} 条")
        print("=" * 60)


if __name__ == '__main__':
    print("=" * 60)
    print("  医学数据分析系统 - 数据同步工具")
    print("=" * 60)
    sync_data()
