"""
数据校验模块
功能：提供医疗数据的范围校验和格式校验
"""

# 医学指标正常范围参考
VALIDATION_RULES = {
    'age': {'min': 0, 'max': 150, 'name': '年龄'},
    'trestbps': {'min': 60, 'max': 300, 'name': '收缩压'},
    'chol': {'min': 50, 'max': 600, 'name': '胆固醇'},
    'thalach': {'min': 30, 'max': 250, 'name': '最大心率'},
    'oldpeak': {'min': 0, 'max': 10, 'name': 'ST段压低'},
    'ca': {'min': 0, 'max': 3, 'name': '主要血管数'},
}


def validate_patient_data(data):
    """校验患者基本信息"""
    errors = []
    
    # 年龄校验
    age = data.get('age')
    if age is not None:
        try:
            age = int(age)
            if age < 0 or age > 150:
                errors.append('年龄应在0-150之间')
        except (ValueError, TypeError):
            errors.append('年龄格式不正确')
    
    # 姓名校验
    name = data.get('name', '').strip()
    if not name:
        errors.append('姓名不能为空')
    elif len(name) > 50:
        errors.append('姓名长度不能超过50个字符')
    
    # 电话校验
    phone = data.get('phone', '').strip()
    if phone and len(phone) > 20:
        errors.append('电话号码格式不正确')
    
    return errors


def validate_indicator_data(data):
    """校验临床指标数据"""
    errors = []
    
    for field, rule in VALIDATION_RULES.items():
        value = data.get(field)
        if value is not None and value != '':
            try:
                value = float(value)
                if value < rule['min'] or value > rule['max']:
                    errors.append(f"{rule['name']}应在{rule['min']}-{rule['max']}之间")
            except (ValueError, TypeError):
                errors.append(f"{rule['name']}格式不正确")
    
    return errors


def validate_prediction_data(data):
    """校验预测输入数据"""
    errors = []
    
    # 年龄必填
    age = data.get('age')
    if not age:
        errors.append('年龄为必填项')
    else:
        try:
            age = int(age)
            if age < 1 or age > 120:
                errors.append('年龄应在1-120之间')
        except (ValueError, TypeError):
            errors.append('年龄格式不正确')
    
    # 收缩压必填
    bp = data.get('trestbps')
    if not bp:
        errors.append('收缩压为必填项')
    else:
        try:
            bp = float(bp)
            if bp < 60 or bp > 300:
                errors.append('收缩压应在60-300mmHg之间')
        except (ValueError, TypeError):
            errors.append('收缩压格式不正确')
    
    return errors
