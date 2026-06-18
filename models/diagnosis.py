from datetime import date

from extensions import db


class DiseaseDiagnosis(db.Model):
    """疾病诊断模型 - 存储患者的诊断信息"""

    __tablename__ = 'disease_diagnosis'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True, comment='诊断ID')
    patient_id = db.Column(db.Integer, db.ForeignKey('patient_info.id'), nullable=False, comment='患者ID')

    disease_type = db.Column(
        db.Enum('高血压', '冠心病', '心律失常', name='disease_type'),
        nullable=False,
        comment='疾病类型'
    )
    diagnosis_date = db.Column(db.Date, comment='诊断日期')
    severity = db.Column(
        db.Enum('轻度', '中度', '重度', name='severity_level'),
        comment='严重程度'
    )
    treatment_plan = db.Column(db.Text, comment='治疗方案')

    def __repr__(self):
        return f'<DiseaseDiagnosis {self.disease_type} patient_id={self.patient_id}>'
