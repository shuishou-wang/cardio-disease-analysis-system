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
