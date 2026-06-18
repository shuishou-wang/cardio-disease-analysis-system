"""
审计日志服务模块
功能：记录系统操作日志
"""

from flask import request
from flask_login import current_user
from extensions import db
from models.audit import AuditLog


def log_operation(action, target_type=None, target_id=None, detail=None):
    """记录操作日志"""
    try:
        user_id = None
        username = 'system'
        
        if current_user.is_authenticated:
            user_id = current_user.id
            username = current_user.username
        
        log = AuditLog(
            user_id=user_id,
            username=username,
            action=action,
            target_type=target_type,
            target_id=target_id,
            detail=detail,
            ip_address=request.remote_addr if request else None
        )
        db.session.add(log)
        db.session.commit()
    except Exception as e:
        print(f'[AUDIT] 日志记录失败: {str(e)}')
        db.session.rollback()


def get_recent_logs(limit=50):
    """获取最近的操作日志"""
    return AuditLog.query.order_by(AuditLog.created_at.desc()).limit(limit).all()


def get_logs_by_user(user_id, limit=50):
    """获取指定用户的操作日志"""
    return AuditLog.query.filter_by(user_id=user_id).order_by(
        AuditLog.created_at.desc()
    ).limit(limit).all()
