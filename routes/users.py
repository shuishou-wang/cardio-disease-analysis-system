"""
用户管理路由模块
功能：管理员对系统用户的增删改查（仅admin可访问）
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required, current_user

from extensions import db
from models.user import User
from routes.auth import admin_required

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
