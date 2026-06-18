"""
数据库初始化脚本
功能：创建数据库、建表、插入默认管理员账户
使用方法：python init_db.py
"""

import pymysql
from app import create_app
from extensions import db
from models.user import User
from models.patient import Patient
from models.indicator import ClinicalIndicator
from models.diagnosis import DiseaseDiagnosis
from models.heart_data import HeartRawData
from models.audit import AuditLog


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
