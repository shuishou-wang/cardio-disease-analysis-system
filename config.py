import os

class Config:
    """Flask应用配置类"""

    # 密钥配置（用于session和CSRF保护）
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'medical-system-secret-key-2024'

    # 数据库配置 - 支持环境变量（Railway部署）和本地配置
    DATABASE_URL = os.environ.get('DATABASE_URL')
    if DATABASE_URL:
        SQLALCHEMY_DATABASE_URI = DATABASE_URL
    else:
        MYSQL_HOST = os.environ.get('MYSQL_HOST', 'localhost')
        MYSQL_PORT = int(os.environ.get('MYSQL_PORT', 3306))
        MYSQL_USER = os.environ.get('MYSQL_USER', 'root')
        MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', 'WangTao123456')
        MYSQL_DB = os.environ.get('MYSQL_DB', 'cardio_db')
        SQLALCHEMY_DATABASE_URI = (
            f'mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@'
            f'{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}?charset=utf8mb4'
        )

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # 文件上传配置
    UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024

    # 机器学习模型目录配置
    ML_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ml_models')
