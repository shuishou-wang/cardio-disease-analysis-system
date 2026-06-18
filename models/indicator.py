from extensions import db


class ClinicalIndicator(db.Model):
    """临床指标模型 - 存储患者的各项临床检查指标"""

    __tablename__ = 'clinical_indicators'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True, comment='记录ID')
    patient_id = db.Column(db.Integer, db.ForeignKey('patient_info.id'), nullable=False, comment='患者ID')

    # 生命体征
    systolic_bp = db.Column(db.Integer, comment='收缩压(mmHg)')
    diastolic_bp = db.Column(db.Integer, comment='舒张压(mmHg)')
    heart_rate = db.Column(db.Integer, comment='心率(次/分)')

    # 血液指标
    cholesterol = db.Column(db.Float, comment='总胆固醇(mmol/L)')
    fasting_blood_sugar = db.Column(db.SmallInteger, comment='空腹血糖是否>120mg/dl：0-否, 1-是')

    # 心电图指标
    ecg_result = db.Column(db.Integer, comment='静息心电图结果：0-正常, 1-ST-T波异常, 2-左心室肥大')
    thalach = db.Column(db.Integer, comment='最大心率(次/分)')
    exang = db.Column(db.SmallInteger, comment='运动诱发心绞痛：0-否, 1-是')
    oldpeak = db.Column(db.Float, comment='运动相对于休息的ST段压低')

    # 生活方式与病史
    smoking_history = db.Column(db.SmallInteger, comment='吸烟史：0-无, 1-有')
    family_history = db.Column(db.SmallInteger, comment='家族心血管病史：0-无, 1-有')

    def __repr__(self):
        return f'<ClinicalIndicator patient_id={self.patient_id}>'
