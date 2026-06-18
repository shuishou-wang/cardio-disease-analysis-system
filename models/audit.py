"""
审计日志模型
功能：记录系统操作日志
"""

from datetime import datetime
from extensions import db


class AuditLog(db.Model):
    """操作审计日志表"""
    
    __tablename__ = 'audit_log'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True, comment='日志ID')
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), comment='操作用户ID')
    username = db.Column(db.String(50), comment='操作用户名')
    action = db.Column(db.String(50), nullable=False, comment='操作类型')
    target_type = db.Column(db.String(50), comment='操作对象类型')
    target_id = db.Column(db.Integer, comment='操作对象ID')
    detail = db.Column(db.Text, comment='操作详情')
    ip_address = db.Column(db.String(50), comment='IP地址')
    created_at = db.Column(db.DateTime, default=datetime.now, comment='操作时间')
    
    def __repr__(self):
        return f'<AuditLog {self.username} {self.action}>'
