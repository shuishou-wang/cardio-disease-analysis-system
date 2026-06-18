from datetime import datetime, date

from extensions import db


class Patient(db.Model):
    """患者信息模型 - 存储患者基本信息"""

    __tablename__ = 'patient_info'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True, comment='患者ID')
    name = db.Column(db.String(50), nullable=False, comment='患者姓名')
    gender = db.Column(db.SmallInteger, nullable=False, comment='性别：0-女, 1-男')
    age = db.Column(db.Integer, nullable=False, comment='年龄')
    phone = db.Column(db.String(20), comment='联系电话')
    admission_date = db.Column(db.Date, comment='入院日期')
    created_at = db.Column(db.DateTime, default=datetime.now, comment='创建时间')

    # 关联临床指标和诊断记录
    indicators = db.relationship('ClinicalIndicator', backref='patient', lazy=True)
    diagnoses = db.relationship('DiseaseDiagnosis', backref='patient', lazy=True)

    def __repr__(self):
        return f'<Patient {self.name}>'
