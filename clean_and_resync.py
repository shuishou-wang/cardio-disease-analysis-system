"""
数据清理与重新同步脚本
功能：
1. 清理 heart_raw_data 中的重复记录
2. 清空并重新同步 patient_info, clinical_indicators, disease_diagnosis
使用方法：python clean_and_resync.py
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


def clean_duplicates():
    """清理 heart_raw_data 中的重复记录"""
    app = create_app()

    with app.app_context():
        # 统计清理前
        before_count = HeartRawData.query.count()
        print(f"\n[清理前] heart_raw_data: {before_count} 条记录")

        # 使用SQL去重：保留每组重复中id最小的记录
        db.session.execute(db.text("""
            DELETE FROM heart_raw_data
            WHERE id NOT IN (
                SELECT min_id FROM (
                    SELECT MIN(id) as min_id
                    FROM heart_raw_data
                    GROUP BY age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, target
                ) AS tmp
            )
        """))
        db.session.commit()

        after_count = HeartRawData.query.count()
        removed = before_count - after_count
        print(f"[清理后] heart_raw_data: {after_count} 条记录 (删除了 {removed} 条重复)")
        print(f"[去重] 唯一记录: {after_count} 条")

        # 清空其他表
        print("\n[清空] 清空 patient_info, clinical_indicators, disease_diagnosis...")
        DiseaseDiagnosis.query.delete()
        ClinicalIndicator.query.delete()
        Patient.query.delete()
        db.session.commit()
        print("[清空] 完成")

        # 重新同步
        print("\n[同步] 从 heart_raw_data 重新同步数据...")
        records = HeartRawData.query.all()
        total = len(records)
        print(f"[同步] 共 {total} 条记录需要同步")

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
            db.session.flush()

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

            # 3. 创建疾病诊断记录
            diseases = []
            if record.hypertension:
                diseases.append('高血压')
            if record.coronary:
                diseases.append('冠心病')
            if record.arrhythmia:
                diseases.append('心律失常')

            # 如果没有诊断但target=1，添加默认诊断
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

        db.session.commit()

        # 最终统计
        print("\n" + "=" * 60)
        print("  清理与同步完成！")
        print(f"  - heart_raw_data: {HeartRawData.query.count()} 条（去重后）")
        print(f"  - patient_info: {Patient.query.count()} 条")
        print(f"  - clinical_indicators: {ClinicalIndicator.query.count()} 条")
        print(f"  - disease_diagnosis: {DiseaseDiagnosis.query.count()} 条")
        print("=" * 60)


if __name__ == '__main__':
    print("=" * 60)
    print("  心内科疾病分析系统 - 数据清理与重新同步")
    print("=" * 60)
    clean_duplicates()
