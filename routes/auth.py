"""
认证路由模块
功能：用户登录、登出、权限装饰器
"""

from functools import wraps
from flask import Blueprint, render_template, redirect, url_for, flash, request
from flask_login import login_user, logout_user, login_required, current_user

from extensions import db
from models.user import User

# 登录尝试记录（生产环境应使用Redis或数据库）
_login_attempts = {}
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_TIME = 300  # 5分钟锁定期

import time

def is_locked_out(username):
    """检查用户是否被锁定"""
    if username in _login_attempts:
        attempts, first_attempt = _login_attempts[username]
        if attempts >= MAX_LOGIN_ATTEMPTS:
            if time.time() - first_attempt < LOCKOUT_TIME:
                return True
            else:
                # 锁定期已过，重置计数
                del _login_attempts[username]
    return False

def record_failed_attempt(username):
    """记录失败的登录尝试"""
    if username in _login_attempts:
        attempts, first_attempt = _login_attempts[username]
        _login_attempts[username] = (attempts + 1, first_attempt)
    else:
        _login_attempts[username] = (1, time.time())

def reset_attempts(username):
    """重置登录尝试计数"""
    if username in _login_attempts:
        del _login_attempts[username]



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
