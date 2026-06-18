"""
============================================================
心内科疾病数据统计与分析系统 - 完整源代码
============================================================
技术栈：Flask + MySQL + ECharts + Scikit-learn
作者：__________
日期：2026年6月
============================================================
"""


# ========================================================
# config.py
# ========================================================

import os

class Config:
    """Flask应用配置类"""

    # 密钥配置（用于session和CSRF保护）
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'medical-system-secret-key-2024'

    # MySQL数据库配置
    MYSQL_HOST = 'localhost'
    MYSQL_PORT = 3306
    MYSQL_USER = 'root'
    MYSQL_PASSWORD = 'WangTao123456'
    MYSQL_DB = 'cardio_db'

    # SQLAlchemy数据库URI（使用PyMySQL作为驱动）
    SQLALCHEMY_DATABASE_URI = (
        f'mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@'
        f'{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}?charset=utf8mb4'
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # 文件上传配置
    UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 最大上传文件大小：16MB

    # 机器学习模型目录配置
    ML_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ml_models')


# ========================================================
# extensions.py
# ========================================================

# extensions.py — 共享扩展实例，避免循环导入
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager

db = SQLAlchemy()
login_manager = LoginManager()
login_manager.login_view = 'auth.login'
login_manager.login_message = '请先登录后再访问该页面。'


# ========================================================
# app.py
# ========================================================

from flask import Flask
from config import Config
from extensions import db, login_manager


def create_app():
    """Flask应用工厂函数"""
    app = Flask(__name__)
    app.config.from_object(Config)

    # 初始化扩展
    db.init_app(app)
    login_manager.init_app(app)

    # 注册蓝图（路由模块）
    from routes.auth import auth_bp
    app.register_blueprint(auth_bp, url_prefix='/auth')

    from routes.dashboard import dashboard_bp
    app.register_blueprint(dashboard_bp)

    from routes.patients import patient_bp
    app.register_blueprint(patient_bp, url_prefix='/patients')

    from routes.indicators import indicator_bp
    app.register_blueprint(indicator_bp, url_prefix='/indicators')

    from routes.diagnosis import diagnosis_bp
    app.register_blueprint(diagnosis_bp, url_prefix='/diagnosis')

    from routes.analysis import analysis_bp
    app.register_blueprint(analysis_bp, url_prefix='/analysis')

    from routes.prediction import prediction_bp
    app.register_blueprint(prediction_bp, url_prefix='/prediction')

    from routes.data_import import import_bp
    app.register_blueprint(import_bp, url_prefix='/import')

    from routes.users import users_bp
    app.register_blueprint(users_bp, url_prefix='/users')

    # 在首次请求时创建数据库表
    @app.before_request
    def create_tables():
        # 仅在第一次请求时执行
        if not hasattr(app, '_tables_created'):
            db.create_all()
            app._tables_created = True

    return app


# Flask-Login用户加载回调
@login_manager.user_loader
def load_user(user_id):
    # User model is defined above
    return User.query.get(int(user_id))


if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=5000)


# ========================================================
# models/user.py
# ========================================================

from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import UserMixin

from extensions import db


class User(UserMixin, db.Model):
    """用户模型 - 存储系统用户信息"""

    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True, comment='用户ID')
    username = db.Column(db.String(50), unique=True, nullable=False, comment='用户名')
    password_hash = db.Column(db.String(255), nullable=False, comment='密码哈希')
    role = db.Column(
        db.Enum('admin', 'doctor', 'user', name='user_role'),
        nullable=False,
        default='user',
        comment='用户角色：admin-管理员, doctor-医生, user-普通用户'
    )
    created_at = db.Column(db.DateTime, default=datetime.now, comment='创建时间')

    def set_password(self, password):
        """设置密码（自动哈希）"""
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        """验证密码"""
        return check_password_hash(self.password_hash, password)

    def is_admin(self):
        """判断是否为管理员"""
        return self.role == 'admin'

    def is_doctor(self):
        """判断是否为医生"""
        return self.role == 'doctor'

    def __repr__(self):
        return f'<User {self.username}>'


# ========================================================
# models/patient.py
# ========================================================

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


# ========================================================
# models/indicator.py
# ========================================================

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


# ========================================================
# models/diagnosis.py
# ========================================================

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


# ========================================================
# models/heart_data.py
# ========================================================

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


# ========================================================
# services/ml_service.py
# ========================================================

"""
机器学习服务模块
功能：加载模型、执行预测、获取模型评估指标
"""

import os
import json
import numpy as np
import joblib
from flask import current_app


# 全局变量缓存已加载的模型和scaler
_models = {}
_scalers = {}
_models_loaded = False

# 默认评估指标（模型文件不存在时使用）
_default_metrics = {
    'hypertension': {
        'logistic_regression': {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.87},
        'decision_tree': {'accuracy': 0.80, 'precision': 0.78, 'recall': 0.82},
        'random_forest': {'accuracy': 0.87, 'precision': 0.85, 'recall': 0.89}
    },
    'coronary': {
        'logistic_regression': {'accuracy': 0.82, 'precision': 0.80, 'recall': 0.84},
        'decision_tree': {'accuracy': 0.78, 'precision': 0.76, 'recall': 0.80},
        'random_forest': {'accuracy': 0.84, 'precision': 0.82, 'recall': 0.86}
    },
    'arrhythmia': {
        'logistic_regression': {'accuracy': 0.78, 'precision': 0.76, 'recall': 0.80},
        'decision_tree': {'accuracy': 0.74, 'precision': 0.72, 'recall': 0.76},
        'random_forest': {'accuracy': 0.80, 'precision': 0.78, 'recall': 0.82}
    }
}


def load_models():
    """从ml_models/目录加载随机森林模型和对应的scaler"""
    global _models, _scalers, _models_loaded

    if _models_loaded:
        return

    try:
        models_dir = current_app.config.get('ML_MODELS_DIR', 'ml_models')

        for disease in ['hypertension', 'coronary', 'arrhythmia']:
            # 加载随机森林模型（效果最好）
            model_path = os.path.join(models_dir, f'random_forest_{disease}.pkl')
            scaler_path = os.path.join(models_dir, f'scaler_{disease}.pkl')

            if os.path.exists(model_path) and os.path.exists(scaler_path):
                _models[disease] = joblib.load(model_path)
                _scalers[disease] = joblib.load(scaler_path)
                print(f'[ML] 模型加载成功: random_forest_{disease}.pkl + scaler')
            else:
                print(f'[ML] 模型文件不存在: {model_path}，将使用规则预测')

        _models_loaded = True

    except Exception as e:
        print(f'[ML] 模型加载失败: {str(e)}')
        _models_loaded = True


def predict(indicators_dict):
    """
    根据临床指标进行疾病预测

    参数:
        indicators_dict: 包含临床指标的字典，键名与heart_raw_data字段一致

    返回:
        dict: 包含三种疾病的预测概率
    """
    load_models()

    # 标准化输入字段
    features = _extract_features(indicators_dict)

    result = {
        'hypertension': {'probability': 0.0, 'risk_level': '低风险', 'method': 'rule'},
        'coronary': {'probability': 0.0, 'risk_level': '低风险', 'method': 'rule'},
        'arrhythmia': {'probability': 0.0, 'risk_level': '低风险', 'method': 'rule'}
    }

    # 如果有模型，使用模型预测（先用scaler标准化特征）
    for disease in ['hypertension', 'coronary', 'arrhythmia']:
        if disease in _models and disease in _scalers:
            try:
                model = _models[disease]
                scaler = _scalers[disease]
                # 标准化特征后预测
                feature_array = np.array([features])
                feature_scaled = scaler.transform(feature_array)
                prob = model.predict_proba(feature_scaled)[0][1]
                result[disease]['probability'] = round(float(prob), 4)
                result[disease]['method'] = 'model'
            except Exception as e:
                print(f'[ML] {disease} 模型预测失败，回退到规则: {str(e)}')
                result[disease]['probability'] = _rule_based_predict(disease, indicators_dict)
        else:
            # 使用规则预测
            result[disease]['probability'] = _rule_based_predict(disease, indicators_dict)

    # 设置风险等级
    for disease in result:
        prob = result[disease]['probability']
        if prob >= 0.7:
            result[disease]['risk_level'] = '高风险'
        elif prob >= 0.4:
            result[disease]['risk_level'] = '中风险'
        else:
            result[disease]['risk_level'] = '低风险'

    return result


def _extract_features(indicators_dict):
    """从输入字典中提取特征向量"""
    return [
        float(indicators_dict.get('age', 0)),
        float(indicators_dict.get('sex', 0)),
        float(indicators_dict.get('cp', 0)),
        float(indicators_dict.get('trestbps', 0)),
        float(indicators_dict.get('chol', 0)),
        float(indicators_dict.get('fbs', 0)),
        float(indicators_dict.get('restecg', 0)),
        float(indicators_dict.get('thalach', 0)),
        float(indicators_dict.get('exang', 0)),
        float(indicators_dict.get('oldpeak', 0)),
        float(indicators_dict.get('slope', 0)),
        float(indicators_dict.get('ca', 0)),
        float(indicators_dict.get('thal', 0))
    ]


def _rule_based_predict(disease, indicators_dict):
    """基于规则的简单预测（模型不可用时的备选方案）"""
    trestbps = float(indicators_dict.get('trestbps', 0))
    cp = int(indicators_dict.get('cp', 0))
    exang = int(indicators_dict.get('exang', 0))
    oldpeak = float(indicators_dict.get('oldpeak', 0))
    restecg = int(indicators_dict.get('restecg', 0))
    thalach = float(indicators_dict.get('thalach', 0))
    chol = float(indicators_dict.get('chol', 0))
    age = float(indicators_dict.get('age', 0))

    if disease == 'hypertension':
        # 高血压规则：收缩压>=140
        if trestbps >= 160:
            return 0.85
        elif trestbps >= 140:
            return 0.65
        elif trestbps >= 120:
            return 0.30
        return 0.10

    elif disease == 'coronary':
        # 冠心病规则：cp==4 或 (exang==1 且 oldpeak>1)
        score = 0.0
        if cp == 4:
            score += 0.4
        if exang == 1:
            score += 0.3
        if oldpeak > 1:
            score += 0.2
        if chol > 240:
            score += 0.1
        return min(score, 0.95)

    elif disease == 'arrhythmia':
        # 心律失常规则：restecg!=0 或 thalach<100 或 thalach>200
        score = 0.0
        if restecg != 0:
            score += 0.35
        if thalach < 100 or thalach > 200:
            score += 0.35
        if age > 60:
            score += 0.15
        return min(score, 0.95)

    return 0.0


def get_model_metrics():
    """获取模型评估指标，优先从 model_metrics.json 读取，不存在则使用默认值"""
    load_models()

    # 尝试从 JSON 文件读取训练后的指标
    metrics_data = _default_metrics
    try:
        models_dir = current_app.config.get('ML_MODELS_DIR', 'ml_models')
        metrics_path = os.path.join(models_dir, 'model_metrics.json')
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r', encoding='utf-8') as f:
                metrics_data = json.load(f)
    except Exception as e:
        print(f'[ML] 读取 model_metrics.json 失败，使用默认指标: {str(e)}')

    # 组装返回结果
    metrics = {}
    for disease in ['hypertension', 'coronary', 'arrhythmia']:
        disease_metrics = metrics_data.get(disease, _default_metrics.get(disease, {}))
        metrics[disease] = {
            'model_loaded': disease in _models,
            **disease_metrics
        }

    return metrics


# ========================================================
# routes/auth.py
# ========================================================

"""
认证路由模块
功能：用户登录、登出、权限装饰器
"""

from functools import wraps
from flask import Blueprint, render_template, redirect, url_for, flash, request
from flask_login import login_user, logout_user, login_required, current_user

from extensions import db
# User model is defined above

# 创建认证蓝图
auth_bp = Blueprint('auth', __name__)


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    """用户登录页面和认证逻辑"""
    # 已登录用户直接跳转到仪表盘
    if current_user.is_authenticated:
        return redirect(url_for('dashboard.dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        # 参数验证
        if not username or not password:
            flash('请输入用户名和密码', 'error')
            return render_template('auth/login.html')

        # 查询用户
        user = User.query.filter_by(username=username).first()

        # 验证用户和密码
        if user is None or not user.check_password(password):
            flash('用户名或密码错误', 'error')
            return render_template('auth/login.html')

        # 登录用户（Flask-Login）
        login_user(user)
        flash(f'欢迎回来，{user.username}！', 'success')

        # 获取next参数，实现登录后跳转
        next_page = request.args.get('next')
        if next_page:
            return redirect(next_page)
        return redirect(url_for('dashboard.dashboard'))

    return render_template('auth/login.html')


@auth_bp.route('/logout')
@login_required
def logout():
    """用户登出"""
    logout_user()
    flash('已成功退出登录', 'info')
    return redirect(url_for('auth.login'))


# ==================== 权限装饰器 ====================

def admin_required(f):
    """管理员权限装饰器 - 仅允许admin角色访问"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            flash('请先登录', 'error')
            return redirect(url_for('auth.login'))
        if current_user.role != 'admin':
            flash('权限不足，需要管理员权限', 'error')
            return redirect(url_for('dashboard.dashboard'))
        return f(*args, **kwargs)
    return decorated_function


def doctor_required(f):
    """医生权限装饰器 - 允许admin和doctor角色访问"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            flash('请先登录', 'error')
            return redirect(url_for('auth.login'))
        if current_user.role not in ('admin', 'doctor'):
            flash('权限不足，需要医生或管理员权限', 'error')
            return redirect(url_for('dashboard.dashboard'))
        return f(*args, **kwargs)
    return decorated_function


# ========================================================
# routes/dashboard.py
# ========================================================

"""
仪表盘路由模块
功能：系统首页，展示统计数据概览
"""

from flask import Blueprint, render_template, redirect, url_for
from flask_login import login_required
from sqlalchemy import func

from extensions import db
# Patient model is defined above
# ClinicalIndicator model is defined above
# DiseaseDiagnosis model is defined above
# HeartRawData model is defined above

# 创建仪表盘蓝图
dashboard_bp = Blueprint('dashboard', __name__)


@dashboard_bp.route('/')
def index():
    """根路径重定向到仪表盘"""
    return redirect(url_for('dashboard.dashboard'))


@dashboard_bp.route('/dashboard')
@login_required
def dashboard():
    """仪表盘页面 - 展示系统统计数据"""
    # 患者总数
    total_patients = Patient.query.count()

    # 临床指标总数
    total_indicators = ClinicalIndicator.query.count()

    # 诊断记录总数
    total_diagnoses = DiseaseDiagnosis.query.count()

    # 疾病种类数
    disease_types_count = db.session.query(
        func.count(func.distinct(DiseaseDiagnosis.disease_type))
    ).scalar()

    # 最近10位患者
    recent_patients = Patient.query.order_by(
        Patient.created_at.desc()
    ).limit(10).all()

    return render_template('dashboard.html',
                           total_patients=total_patients,
                           total_indicators=total_indicators,
                           total_diagnoses=total_diagnoses,
                           disease_types_count=disease_types_count,
                           recent_patients=recent_patients)


# ========================================================
# routes/patients.py
# ========================================================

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
# Patient model is defined above
# ClinicalIndicator model is defined above
# DiseaseDiagnosis model is defined above
# doctor_required is defined above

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
        if not name or gender is None or age is None:
            flash('请填写必填字段（姓名、性别、年龄）', 'error')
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


# ========================================================
# routes/indicators.py
# ========================================================

"""
临床指标管理路由模块
功能：临床检查指标的增删改查
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from extensions import db
# ClinicalIndicator model is defined above
# Patient model is defined above
# doctor_required is defined above

# 创建临床指标蓝图
indicator_bp = Blueprint('indicators', __name__)


@indicator_bp.route('/')
@login_required
def indicator_list():
    """临床指标列表页面 - 包含患者信息，支持分页"""
    page = request.args.get('page', 1, type=int)
    per_page = 10

    # 联表查询，获取指标及其患者信息
    pagination = db.session.query(ClinicalIndicator, Patient).join(
        Patient, ClinicalIndicator.patient_id == Patient.id
    ).order_by(ClinicalIndicator.id.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    return render_template('indicators/list.html',
                           records=pagination.items,
                           pagination=pagination)


@indicator_bp.route('/add', methods=['GET', 'POST'])
@login_required
def add_indicator():
    """添加临床指标记录"""
    # 获取所有患者列表（用于下拉选择）
    patients = Patient.query.order_by(Patient.name).all()

    if request.method == 'POST':
        # 获取表单数据
        patient_id = request.form.get('patient_id', type=int)
        systolic_bp = request.form.get('systolic_bp', type=int)
        diastolic_bp = request.form.get('diastolic_bp', type=int)
        heart_rate = request.form.get('heart_rate', type=int)
        cholesterol = request.form.get('cholesterol', type=float)
        fasting_blood_sugar = request.form.get('fasting_blood_sugar', type=int)
        ecg_result = request.form.get('ecg_result', type=int)
        thalach = request.form.get('thalach', type=int)
        exang = request.form.get('exang', type=int)
        oldpeak = request.form.get('oldpeak', type=float)
        smoking_history = request.form.get('smoking_history', type=int)
        family_history = request.form.get('family_history', type=int)

        # 参数验证
        if not patient_id:
            flash('请选择患者', 'error')
            return render_template('indicators/add.html', patients=patients)

        # 创建指标记录
        indicator = ClinicalIndicator(
            patient_id=patient_id,
            systolic_bp=systolic_bp,
            diastolic_bp=diastolic_bp,
            heart_rate=heart_rate,
            cholesterol=cholesterol,
            fasting_blood_sugar=fasting_blood_sugar,
            ecg_result=ecg_result,
            thalach=thalach,
            exang=exang,
            oldpeak=oldpeak,
            smoking_history=smoking_history,
            family_history=family_history
        )

        db.session.add(indicator)
        db.session.commit()
        flash('临床指标记录添加成功！', 'success')
        return redirect(url_for('indicators.indicator_list'))

    return render_template('indicators/add.html', patients=patients)


@indicator_bp.route('/edit/<int:id>', methods=['GET', 'POST'])
@login_required
def edit_indicator(id):
    """编辑临床指标记录"""
    indicator = ClinicalIndicator.query.get_or_404(id)
    patients = Patient.query.order_by(Patient.name).all()

    if request.method == 'POST':
        # 更新指标数据
        indicator.patient_id = request.form.get('patient_id', type=int)
        indicator.systolic_bp = request.form.get('systolic_bp', type=int)
        indicator.diastolic_bp = request.form.get('diastolic_bp', type=int)
        indicator.heart_rate = request.form.get('heart_rate', type=int)
        indicator.cholesterol = request.form.get('cholesterol', type=float)
        indicator.fasting_blood_sugar = request.form.get('fasting_blood_sugar', type=int)
        indicator.ecg_result = request.form.get('ecg_result', type=int)
        indicator.thalach = request.form.get('thalach', type=int)
        indicator.exang = request.form.get('exang', type=int)
        indicator.oldpeak = request.form.get('oldpeak', type=float)
        indicator.smoking_history = request.form.get('smoking_history', type=int)
        indicator.family_history = request.form.get('family_history', type=int)

        if not indicator.patient_id:
            flash('请选择患者', 'error')
            return render_template('indicators/edit.html', indicator=indicator, patients=patients)

        db.session.commit()
        flash('临床指标记录更新成功！', 'success')
        return redirect(url_for('indicators.indicator_list'))

    return render_template('indicators/edit.html', indicator=indicator, patients=patients)


@indicator_bp.route('/delete/<int:id>', methods=['POST'])
@login_required
@doctor_required
def delete_indicator(id):
    """删除临床指标记录"""
    indicator = ClinicalIndicator.query.get_or_404(id)
    db.session.delete(indicator)
    db.session.commit()
    flash('临床指标记录已删除', 'success')
    return redirect(url_for('indicators.indicator_list'))


# ========================================================
# routes/diagnosis.py
# ========================================================

"""
疾病诊断管理路由模块
功能：疾病诊断记录的增删改查
"""

from datetime import datetime
from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required

from extensions import db
# DiseaseDiagnosis model is defined above
# doctor_required is defined above
# Patient model is defined above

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


# ========================================================
# routes/analysis.py
# ========================================================

"""
数据分析路由模块
功能：提供各类统计数据的API接口，用于ECharts可视化
"""

from flask import Blueprint, render_template, jsonify
from flask_login import login_required
from sqlalchemy import func, case

from extensions import db
# HeartRawData model is defined above
# DiseaseDiagnosis model is defined above

# 创建数据分析蓝图
analysis_bp = Blueprint('analysis', __name__)


@analysis_bp.route('/')
@login_required
def analysis_page():
    """数据分析页面"""
    return render_template('analysis.html')


@analysis_bp.route('/api/disease-distribution')
@login_required
def disease_distribution():
    """疾病分布统计 - 从heart_raw_data统计target分布"""
    # 统计患病和未患病人数
    stats = db.session.query(
        HeartRawData.target,
        func.count(HeartRawData.id)
    ).group_by(HeartRawData.target).all()

    result = {
        'labels': ['健康', '患病'],
        'values': [0, 0]
    }
    for target, count in stats:
        if target == 0:
            result['values'][0] = count
        elif target == 1:
            result['values'][1] = count

    return jsonify(result)


@analysis_bp.route('/api/gender-distribution')
@login_required
def gender_distribution():
    """性别分布统计"""
    stats = db.session.query(
        HeartRawData.sex,
        func.count(HeartRawData.id)
    ).group_by(HeartRawData.sex).all()

    result = {
        'labels': ['女性', '男性'],
        'values': [0, 0]
    }
    for sex, count in stats:
        if sex == 0:
            result['values'][0] = count
        elif sex == 1:
            result['values'][1] = count

    return jsonify(result)


@analysis_bp.route('/api/age-distribution')
@login_required
def age_distribution():
    """年龄分布统计 - 按年龄分组"""
    # 使用case语句进行分组统计
    stats = db.session.query(
        case(
            (HeartRawData.age <= 30, '0-30岁'),
            (HeartRawData.age <= 40, '31-40岁'),
            (HeartRawData.age <= 50, '41-50岁'),
            (HeartRawData.age <= 60, '51-60岁'),
            else_='60岁以上'
        ).label('age_group'),
        func.count(HeartRawData.id)
    ).group_by('age_group').all()

    # 按固定顺序排列
    order = ['0-30岁', '31-40岁', '41-50岁', '51-60岁', '60岁以上']
    stats_dict = {group: count for group, count in stats}

    result = {
        'labels': order,
        'values': [stats_dict.get(g, 0) for g in order]
    }

    return jsonify(result)


@analysis_bp.route('/api/severity-distribution')
@login_required
def severity_distribution():
    """疾病严重程度分布统计"""
    stats = db.session.query(
        DiseaseDiagnosis.severity,
        func.count(DiseaseDiagnosis.id)
    ).group_by(DiseaseDiagnosis.severity).all()

    result = {
        'labels': [],
        'values': []
    }
    for severity, count in stats:
        result['labels'].append(severity if severity else '未分级')
        result['values'].append(count)

    return jsonify(result)


@analysis_bp.route('/api/correlation/<indicator>')
@login_required
def correlation_data(indicator):
    """指标与目标的相关性数据"""
    # 支持的指标字段映射
    indicator_map = {
        'age': HeartRawData.age,
        'trestbps': HeartRawData.trestbps,
        'chol': HeartRawData.chol,
        'thalach': HeartRawData.thalach,
        'oldpeak': HeartRawData.oldpeak,
        'heart_rate': HeartRawData.thalach,
        'cholesterol': HeartRawData.chol,
        'systolic_bp': HeartRawData.trestbps
    }

    if indicator not in indicator_map:
        return jsonify({'error': '不支持的指标类型'}), 400

    field = indicator_map[indicator]

    # 获取数据
    records = db.session.query(field, HeartRawData.target).filter(
        field.isnot(None)
    ).all()

    healthy = [float(val) for val, t in records if t == 0]
    sick = [float(val) for val, t in records if t == 1]

    result = {
        'indicator': indicator,
        'healthy': healthy,
        'sick': sick
    }

    return jsonify(result)


@analysis_bp.route('/api/bp-age')
@login_required
def bp_age_scatter():
    """血压与年龄的散点图数据"""
    records = db.session.query(
        HeartRawData.age,
        HeartRawData.trestbps,
        HeartRawData.target
    ).filter(
        HeartRawData.trestbps.isnot(None)
    ).all()

    healthy = [{'x': age, 'y': bp} for age, bp, t in records if t == 0]
    sick = [{'x': age, 'y': bp} for age, bp, t in records if t == 1]

    result = {
        'healthy': healthy,
        'sick': sick
    }

    return jsonify(result)


@analysis_bp.route('/api/cholesterol-distribution')
@login_required
def cholesterol_distribution():
    """胆固醇分布统计"""
    records = db.session.query(HeartRawData.chol).filter(
        HeartRawData.chol.isnot(None)
    ).all()

    # 按范围分组
    ranges = {
        '低(<200)': 0,
        '正常(200-240)': 0,
        '高(>240)': 0
    }
    for (chol,) in records:
        if chol < 200:
            ranges['低(<200)'] += 1
        elif chol <= 240:
            ranges['正常(200-240)'] += 1
        else:
            ranges['高(>240)'] += 1

    result = {
        'labels': list(ranges.keys()),
        'values': list(ranges.values())
    }

    return jsonify(result)


# ========================================================
# routes/prediction.py
# ========================================================

"""
机器学习预测路由模块
功能：基于临床指标进行心血管疾病风险预测
"""

from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required

# ML service is defined above

# 创建预测蓝图
prediction_bp = Blueprint('prediction', __name__)


@prediction_bp.route('/')
@login_required
def prediction_page():
    """预测页面 - 展示输入表单"""
    return render_template('prediction.html')


@prediction_bp.route('/predict', methods=['POST'])
@login_required
def do_predict():
    """执行预测 - 接收JSON格式的临床指标，返回预测结果"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': '请提供有效的JSON数据'}), 400

        # 调用预测服务
        result = predict(data)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': f'预测失败：{str(e)}'}), 500



@prediction_bp.route('/model-report')
@login_required
def model_report():
    """模型评估报告页面"""
    return render_template('model_report.html')


@prediction_bp.route('/model-info')
@login_required
def model_info():
    """获取模型评估指标"""
    metrics = get_model_metrics()
    return jsonify(metrics)


# ========================================================
# routes/data_import.py
# ========================================================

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
# HeartRawData model is defined above
# Patient model is defined above
# ClinicalIndicator model is defined above
# admin_required is defined above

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


# ========================================================
# routes/users.py
# ========================================================

"""
用户管理路由模块
功能：管理员对系统用户的增删改查（仅admin可访问）
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required, current_user

from extensions import db
# User model is defined above
# admin_required is defined above

# 创建用户管理蓝图
users_bp = Blueprint('users', __name__)


@users_bp.route('/')
@login_required
@admin_required
def user_list():
    """用户列表页面（仅管理员）"""
    users = User.query.order_by(User.created_at.desc()).all()
    return render_template('users/list.html', users=users)


@users_bp.route('/add', methods=['GET', 'POST'])
@login_required
@admin_required
def add_user():
    """添加用户"""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        role = request.form.get('role', 'user').strip()

        # 参数验证
        if not username or not password:
            flash('请输入用户名和密码', 'error')
            return render_template('users/add.html')

        if role not in ('admin', 'doctor', 'user'):
            flash('无效的用户角色', 'error')
            return render_template('users/add.html')

        # 检查用户名是否已存在
        existing = User.query.filter_by(username=username).first()
        if existing:
            flash(f'用户名 {username} 已存在', 'error')
            return render_template('users/add.html')

        # 创建用户
        user = User(username=username, role=role)
        user.set_password(password)

        db.session.add(user)
        db.session.commit()
        flash(f'用户 {username} 创建成功！', 'success')
        return redirect(url_for('users.user_list'))

    return render_template('users/add.html')


@users_bp.route('/edit/<int:id>', methods=['GET', 'POST'])
@login_required
@admin_required
def edit_user(id):
    """编辑用户信息"""
    user = User.query.get_or_404(id)

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        role = request.form.get('role', '').strip()
        password = request.form.get('password', '').strip()

        # 参数验证
        if not username:
            flash('用户名不能为空', 'error')
            return render_template('users/edit.html', user=user)

        if role not in ('admin', 'doctor', 'user'):
            flash('无效的用户角色', 'error')
            return render_template('users/edit.html', user=user)

        # 检查用户名是否与其他用户冲突
        existing = User.query.filter(User.username == username, User.id != id).first()
        if existing:
            flash(f'用户名 {username} 已被其他用户使用', 'error')
            return render_template('users/edit.html', user=user)

        # 更新用户信息
        user.username = username
        user.role = role

        # 如果提供了新密码，则更新密码
        if password:
            user.set_password(password)

        db.session.commit()
        flash(f'用户 {username} 信息更新成功！', 'success')
        return redirect(url_for('users.user_list'))

    return render_template('users/edit.html', user=user)


@users_bp.route('/delete/<int:id>', methods=['POST'])
@login_required
@admin_required
def delete_user(id):
    """删除用户（不能删除自己）"""
    user = User.query.get_or_404(id)

    # 防止管理员删除自己
    if user.id == current_user.id:
        flash('不能删除当前登录的用户', 'error')
        return redirect(url_for('users.user_list'))

    username = user.username
    db.session.delete(user)
    db.session.commit()
    flash(f'用户 {username} 已删除', 'success')
    return redirect(url_for('users.user_list'))


# ========================================================
# init_db.py
# ========================================================

"""
数据库初始化脚本
功能：创建数据库、建表、插入默认管理员账户
使用方法：python init_db.py
"""

import pymysql
from app import create_app
from extensions import db
# User model is defined above
# Patient model is defined above
# ClinicalIndicator model is defined above
# DiseaseDiagnosis model is defined above
# HeartRawData model is defined above


def create_database():
    """创建MySQL数据库（如果不存在）"""
    print("正在连接MySQL服务器...")
    conn = pymysql.connect(
        host='localhost',
        port=3306,
        user='root',
        password='WangTao123456',
        charset='utf8mb4'
    )
    cursor = conn.cursor()

    print("正在创建数据库 cardio_db（如不存在）...")
    cursor.execute(
        "CREATE DATABASE IF NOT EXISTS cardio_db "
        "DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
    )
    conn.commit()
    cursor.close()
    conn.close()
    print("数据库创建完成。")


def create_tables(app):
    """创建所有数据库表"""
    print("正在创建数据库表...")
    with app.app_context():
        # 导入所有模型，确保它们被注册
        import models.user
        import models.patient
        import models.indicator
        import models.diagnosis
        import models.heart_data

        db.create_all()
        print("所有表创建完成。")


def insert_default_admin(app):
    """插入默认管理员账户"""
    print("正在检查默认管理员账户...")
    with app.app_context():
        existing = User.query.filter_by(username='admin').first()
        if existing:
            print("管理员账户已存在，跳过插入。")
            return

        admin = User(
            username='admin',
            role='admin'
        )
        admin.set_password('admin123')

        db.session.add(admin)
        db.session.commit()
        print("默认管理员账户创建成功（用户名: admin, 密码: admin123）")


def main():
    """主函数"""
    print("=" * 50)
    print("  医学数据分析系统 - 数据库初始化")
    print("=" * 50)

    # 第一步：创建数据库
    create_database()

    # 第二步：创建Flask应用并建表
    app = create_app()
    create_tables(app)

    # 第三步：插入默认管理员
    insert_default_admin(app)

    print("=" * 50)
    print("  数据库初始化完成！")
    print("=" * 50)


if __name__ == '__main__':
    main()


# ========================================================
# import_data.py
# ========================================================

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
# HeartRawData model is defined above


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


# ========================================================
# train_models.py
# ========================================================

"""
心脏疾病机器学习模型训练脚本
功能：加载数据、训练3种模型（逻辑回归、决策树、随机森林）、保存模型和评估指标
用法：python train_models.py
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib


# ==================== 配置 ====================

# 基础目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据文件路径
DATA_DIR = os.path.join(BASE_DIR, 'data')
HEART_CSV = os.path.join(DATA_DIR, 'heart.csv')
UCI_CSV = os.path.join(DATA_DIR, 'UCI Heart Disease Dataset.csv')

# 模型输出目录
MODELS_DIR = os.path.join(BASE_DIR, 'ml_models')

# 特征列
FEATURE_COLS = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

# 训练参数
TEST_SIZE = 0.2
RANDOM_STATE = 42


# ==================== 数据加载与预处理 ====================

def load_and_combine_data():
    """加载并合并两个数据集"""
    dfs = []

    # 加载 heart.csv
    if os.path.exists(HEART_CSV):
        df1 = pd.read_csv(HEART_CSV)
        print(f"[数据] 已加载 heart.csv: {len(df1)} 条记录")
        dfs.append(df1)
    else:
        print(f"[警告] 文件不存在: {HEART_CSV}")

    # 加载 UCI Heart Disease Dataset.csv
    if os.path.exists(UCI_CSV):
        df2 = pd.read_csv(UCI_CSV)
        print(f"[数据] 已加载 UCI Heart Disease Dataset.csv: {len(df2)} 条记录")
        dfs.append(df2)
    else:
        print(f"[警告] 文件不存在: {UCI_CSV}")

    if not dfs:
        raise FileNotFoundError("未找到任何数据文件，请确保 data/ 目录下有 heart.csv 或 UCI Heart Disease Dataset.csv")

    # 合并数据集
    combined = pd.concat(dfs, ignore_index=True)
    print(f"[数据] 合并后总记录数: {len(combined)}")

    # 确保特征列存在，缺失列用0填充
    for col in FEATURE_COLS:
        if col not in combined.columns:
            print(f"[警告] 缺少特征列 '{col}'，已用0填充")
            combined[col] = 0

    # 缺失值处理
    print("[预处理] 缺失值检查:")
    missing_before = combined[FEATURE_COLS].isnull().sum().sum()
    print(f"  缺失值总数: {missing_before}")

    if missing_before > 0:
        # 数值型特征用中位数填充
        for col in FEATURE_COLS:
            if combined[col].isnull().any():
                median_val = combined[col].median()
                fill_count = combined[col].isnull().sum()
                combined[col].fillna(median_val, inplace=True)
                print(f"  '{col}' 缺失 {fill_count} 条，已用中位数 {median_val:.2f} 填充")
        print(f"[预处理] 缺失值填充完成")
    else:
        print(f"  无缺失值，无需填充")

    return combined


def derive_labels(df):
    """
    根据规则生成3种疾病标签

    规则说明：
    - hypertension（高血压）: trestbps >= 140
    - coronary（冠心病）: cp==4 或 (exang==1 且 oldpeak>1)
    - arrhythmia（心律失常）: restecg!=0 或 thalach<100 或 thalach>200
    """
    df = df.copy()

    df['hypertension'] = (df['trestbps'] >= 140).astype(int)
    df['coronary'] = ((df['cp'] == 4) | ((df['exang'] == 1) & (df['oldpeak'] > 1))).astype(int)
    df['arrhythmia'] = ((df['restecg'] != 0) | (df['thalach'] < 100) | (df['thalach'] > 200)).astype(int)

    # 打印标签分布
    for label in ['hypertension', 'coronary', 'arrhythmia']:
        pos_count = df[label].sum()
        neg_count = len(df) - pos_count
        print(f"[标签] {label}: 阳性={pos_count}, 阴性={neg_count}, 阳性率={pos_count/len(df)*100:.1f}%")

    return df


# ==================== 模型训练 ====================

def train_single_model(model, X_train, X_test, y_train, y_test):
    """训练单个模型并返回评估指标"""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        'accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
        'precision': round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        'f1_score': round(float(f1_score(y_test, y_pred, zero_division=0)), 4)
    }
    return model, metrics


def train_disease_models(df, disease_label, feature_cols=None):
    """
    为指定疾病训练3种模型

    返回：
        dict: 包含各模型的评估指标
    """
    print(f"\n{'='*50}")
    print(f"[训练] 开始训练 {disease_label} 相关模型...")
    print(f"{'='*50}")

    # 准备特征和标签
    cols = feature_cols if feature_cols else FEATURE_COLS
    X = df[cols].values
    y = df[disease_label].values

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"[划分] 训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")

    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 保存scaler
    scaler_path = os.path.join(MODELS_DIR, f'scaler_{disease_label}.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"[保存] Scaler -> {scaler_path}")

    # 定义模型
    models_config = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        'decision_tree': DecisionTreeClassifier(random_state=RANDOM_STATE),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    }

    all_metrics = {}

    for model_name, model in models_config.items():
        print(f"\n  [模型] 训练 {model_name}...")

        trained_model, metrics = train_single_model(
            model, X_train_scaled, X_test_scaled, y_train, y_test
        )

        # 保存模型
        model_path = os.path.join(MODELS_DIR, f'{model_name}_{disease_label}.pkl')
        joblib.dump(trained_model, model_path)
        print(f"  [保存] 模型 -> {model_path}")
        print(f"  [指标] 准确率={metrics['accuracy']}, 精确率={metrics['precision']}, 召回率={metrics['recall']}, F1={metrics['f1_score']}")

        all_metrics[model_name] = metrics

    return all_metrics


# ==================== 主流程 ====================

def main():
    """主训练流程"""
    print("=" * 60)
    print("    心脏疾病机器学习模型训练脚本")
    print("=" * 60)

    # 创建模型输出目录
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"[配置] 模型输出目录: {MODELS_DIR}")

    # 1. 加载数据
    print("\n[步骤 1/4] 加载数据...")
    df = load_and_combine_data()

    # 2. 生成疾病标签
    print("\n[步骤 2/4] 生成疾病标签...")
    df = derive_labels(df)

    # 3. 训练模型
    print("\n[步骤 3/4] 训练模型...")
    all_metrics = {}

    # 使用原始target标签（0=健康, 1=患病）训练，避免数据泄漏
    # 同时保留3种疾病标签用于展示
    all_metrics['heart_disease'] = train_disease_models(df, 'target')
    
    # 为3种疾病分别训练（使用不同特征子集避免泄漏）
    # 高血压：排除trestbps相关特征
    hypertension_features = [c for c in FEATURE_COLS if c not in ['trestbps']]
    all_metrics['hypertension'] = train_disease_models(df, 'hypertension', feature_cols=hypertension_features)
    
    # 冠心病：排除cp、exang、oldpeak
    coronary_features = [c for c in FEATURE_COLS if c not in ['cp', 'exang', 'oldpeak']]
    all_metrics['coronary'] = train_disease_models(df, 'coronary', feature_cols=coronary_features)
    
    # 心律失常：排除restecg、thalach
    arrhythmia_features = [c for c in FEATURE_COLS if c not in ['restecg', 'thalach']]
    all_metrics['arrhythmia'] = train_disease_models(df, 'arrhythmia', feature_cols=arrhythmia_features)

    # 4. 保存评估指标
    print("\n[步骤 4/4] 保存评估指标...")
    metrics_path = os.path.join(MODELS_DIR, 'model_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"[保存] 评估指标 -> {metrics_path}")

    # 打印结果汇总
    print("\n" + "=" * 60)
    print("    训练完成 - 结果汇总")
    print("=" * 60)

    for disease, models in all_metrics.items():
        print(f"\n  [{disease}]")
        for model_name, metrics in models.items():
            print(f"    {model_name:25s} | 准确率={metrics['accuracy']:.4f} | 精确率={metrics['precision']:.4f} | 召回率={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f}")

    # 列出生成的文件
    print(f"\n[完成] 所有模型文件已保存至: {MODELS_DIR}")
    saved_files = sorted(os.listdir(MODELS_DIR))
    for fname in saved_files:
        fpath = os.path.join(MODELS_DIR, fname)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  - {fname} ({size_kb:.1f} KB)")

    print("\n训练脚本执行完毕！")


if __name__ == '__main__':
    main()

