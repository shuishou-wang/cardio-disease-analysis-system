from extensions import db


class HeartRawData(db.Model):
    """心脏原始数据模型 - 存储CSV导入的心血管数据集"""

    __tablename__ = 'heart_raw_data'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True, comment='记录ID')

    # 原始数据字段（与CSV列对应）
    age = db.Column(db.Integer, comment='年龄')
    sex = db.Column(db.SmallInteger, comment='性别：0-女, 1-男')
    cp = db.Column(db.Integer, comment='胸痛类型：0-典型心绞痛, 1-非典型心绞痛, 2-非心绞痛, 3-无症状')
    trestbps = db.Column(db.Integer, comment='静息血压(mmHg)')
    chol = db.Column(db.Integer, comment='血清胆固醇(mg/dl)')
    fbs = db.Column(db.SmallInteger, comment='空腹血糖>120mg/dl：0-否, 1-是')
    restecg = db.Column(db.Integer, comment='静息心电图结果：0-正常, 1-ST-T波异常, 2-左心室肥大')
    thalach = db.Column(db.Integer, comment='最大心率(次/分)')
    exang = db.Column(db.SmallInteger, comment='运动诱发心绞痛：0-否, 1-是')
    oldpeak = db.Column(db.Float, comment='运动相对于休息的ST段压低')
    slope = db.Column(db.Integer, comment='ST段斜率：0-上升, 1-平坦, 2-下降')
    ca = db.Column(db.Integer, comment='主要血管数目(0-3)')
    thal = db.Column(db.Integer, comment='地中海贫血：0-正常, 1-固定缺陷, 2-可逆缺陷')

    # 目标标签
    target = db.Column(db.SmallInteger, comment='是否患病：0-否, 1-是')

    # 衍生字段（从数据中推导的疾病标签）
    hypertension = db.Column(db.SmallInteger, comment='是否高血压：0-否, 1-是')
    coronary = db.Column(db.SmallInteger, comment='是否冠心病：0-否, 1-是')
    arrhythmia = db.Column(db.SmallInteger, comment='是否心律失常：0-否, 1-是')

    # 数据来源
    source = db.Column(db.String(50), comment='数据来源（如：CSV导入、手动录入等）')

    def __repr__(self):
        return f'<HeartRawData id={self.id}>'
