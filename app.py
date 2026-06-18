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

    # CSRF Token上下文处理器
    @app.context_processor
    def inject_csrf_token():
        from extensions import generate_csrf_token
        return dict(csrf_token=generate_csrf_token)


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
    from models.user import User
    return User.query.get(int(user_id))


if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=5000)
