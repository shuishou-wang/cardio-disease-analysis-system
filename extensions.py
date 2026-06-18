"""
Flask扩展初始化
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager

db = SQLAlchemy()
login_manager = LoginManager()

# 简单CSRF Token生成
import secrets

def generate_csrf_token():
    """生成CSRF Token"""
    if '_csrf_token' not in __import__('flask').session:
        __import__('flask').session['_csrf_token'] = secrets.token_hex(32)
    return __import__('flask').session['_csrf_token']

def validate_csrf_token(token):
    """验证CSRF Token"""
    session_token = __import__('flask').session.get('_csrf_token')
    return session_token and session_token == token
