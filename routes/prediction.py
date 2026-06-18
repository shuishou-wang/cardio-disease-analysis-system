"""
机器学习预测路由模块
功能：基于临床指标进行心血管疾病风险预测
"""

from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required

from services.ml_service import predict, get_model_metrics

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



@prediction_bp.route('/generate-report', methods=['POST'])
@login_required
def generate_report():
    """生成临床诊断报告"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': '请提供患者数据'}), 400
        
        from services.ml_service import predict
        prediction = predict(data)
        report = _build_clinical_report(data, prediction)
        return jsonify(report)
    except Exception as e:
        return jsonify({'error': f'报告生成失败：{str(e)}'}), 500


def _build_clinical_report(data, prediction):
    """构建临床诊断报告"""
    from datetime import datetime
    
    age = data.get('age', '未知')
    sex = '男' if data.get('sex') == 1 else '女'
    
    risk_summary = []
    for disease, name in [('hypertension', '高血压'), ('coronary', '冠心病'), ('arrhythmia', '心律失常')]:
        prob = prediction[disease]['probability']
        level = prediction[disease]['risk_level']
        risk_summary.append(f'{name}：{level}（概率{prob*100:.1f}%）')
    
    recommendations = []
    if prediction['hypertension']['probability'] > 0.5:
        recommendations.append('建议低盐饮食，定期监测血压')
    if prediction['coronary']['probability'] > 0.5:
        recommendations.append('建议进行心电图和心脏彩超检查')
    if prediction['arrhythmia']['probability'] > 0.5:
        recommendations.append('建议进行24小时动态心电图监测')
    if not recommendations:
        recommendations.append('目前各项指标风险较低，建议保持健康生活方式')
    
    report = {
        'report_id': f'RPT-{datetime.now().strftime("%Y%m%d%H%M%S")}',
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'patient_info': {'age': age, 'sex': sex, 'bp': data.get('trestbps', '未知'), 'cholesterol': data.get('chol', '未知')},
        'risk_assessment': risk_summary,
        'recommendations': recommendations,
        'disclaimer': '本报告仅供参考，不能替代医生的专业诊断。如有异常请及时就医。'
    }
    return report


@prediction_bp.route('/model-info')
@login_required
def model_info():
    """获取模型评估指标"""
    metrics = get_model_metrics()
    return jsonify(metrics)
