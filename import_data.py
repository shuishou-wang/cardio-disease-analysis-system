"""
数据导入脚本
功能：读取heart.csv和UCI Heart Disease Dataset.csv，导入到heart_raw_data表
      并根据规则推导高血压、冠心病、心律失常标签
使用方法：python import_data.py
"""

import csv
import os
from app import create_app
from extensions import db
from models.heart_data import HeartRawData


def derive_disease_labels(row):
    """
    根据原始数据推导疾病标签

    规则：
    - 高血压(hypertension): trestbps >= 140
    - 冠心病(coronary): cp==4 或 (exang==1 且 oldpeak>1)
    - 心律失常(arrhythmia): restecg!=0 或 thalach<100 或 thalach>200
    """
    trestbps = row.get('trestbps', 0)
    cp = row.get('cp', 0)
    exang = row.get('exang', 0)
    oldpeak = row.get('oldpeak', 0)
    restecg = row.get('restecg', 0)
    thalach = row.get('thalach', 0)

    hypertension = 1 if trestbps >= 140 else 0
    coronary = 1 if (cp == 4 or (exang == 1 and oldpeak > 1)) else 0
    arrhythmia = 1 if (restecg != 0 or thalach < 100 or thalach > 200) else 0

    return hypertension, coronary, arrhythmia


def import_csv_file(filepath, source):
    """
    导入单个CSV文件到heart_raw_data表

    参数:
        filepath: CSV文件路径
        source: 数据来源标识（'heart' 或 'uci'）
    返回:
        导入的记录数
    """
    count = 0
    skipped = 0

    print(f"  正在读取文件: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                # 解析字段值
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
            except (ValueError, TypeError) as e:
                skipped += 1
                continue

            # 推导疾病标签
            parsed = {
                'trestbps': trestbps, 'cp': cp, 'exang': exang,
                'oldpeak': oldpeak, 'restecg': restecg, 'thalach': thalach
            }
            hypertension, coronary, arrhythmia = derive_disease_labels(parsed)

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

            # 每500条提交一次
            if count % 500 == 0:
                db.session.commit()
                print(f"    已导入 {count} 条...")

    # 最终提交
    db.session.commit()

    if skipped > 0:
        print(f"  跳过 {skipped} 条无法解析的记录")

    return count


def main():
    """主函数"""
    print("=" * 60)
    print("  医学数据分析系统 - CSV数据导入工具")
    print("=" * 60)

    # 创建Flask应用
    app = create_app()
    data_dir = app.config.get('UPLOAD_FOLDER', 'data')

    with app.app_context():
        # 导入 heart.csv
        heart_file = os.path.join(data_dir, 'heart.csv')
        if os.path.exists(heart_file):
            print(f"\n[1/2] 导入 heart.csv (来源: heart)...")
            count = import_csv_file(heart_file, source='heart')
            print(f"  -> heart.csv 导入完成，共 {count} 条记录")
        else:
            print(f"\n[1/2] 未找到 {heart_file}，跳过")

        # 导入 UCI Heart Disease Dataset.csv
        uci_file = os.path.join(data_dir, 'UCI Heart Disease Dataset.csv')
        if os.path.exists(uci_file):
            print(f"\n[2/2] 导入 UCI Heart Disease Dataset.csv (来源: uci)...")
            count = import_csv_file(uci_file, source='uci')
            print(f"  -> UCI数据集导入完成，共 {count} 条记录")
        else:
            print(f"\n[2/2] 未找到 {uci_file}，跳过")

        # 统计结果
        total = HeartRawData.query.count()
        hypertension_count = HeartRawData.query.filter_by(hypertension=1).count()
        coronary_count = HeartRawData.query.filter_by(coronary=1).count()
        arrhythmia_count = HeartRawData.query.filter_by(arrhythmia=1).count()

        print("\n" + "=" * 60)
        print(f"  导入完成！数据库中共有 {total} 条记录")
        print(f"  - 高血压: {hypertension_count} 条")
        print(f"  - 冠心病: {coronary_count} 条")
        print(f"  - 心律失常: {arrhythmia_count} 条")
        print("=" * 60)


if __name__ == '__main__':
    main()
