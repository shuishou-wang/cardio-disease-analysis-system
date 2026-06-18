/**
 * Prediction Page JavaScript
 */
document.addEventListener('DOMContentLoaded', function () {
    var form = document.getElementById('predictionForm');
    if (!form) return;

    var resultsSection = document.getElementById('predictionResults');
    var modelInfoSection = document.getElementById('modelInfo');
    var submitBtn = form.querySelector('button[type="submit"]');

    /* ---- Form Submission ---- */
    form.addEventListener('submit', function (e) {
        e.preventDefault();

        // Gather form data
        var payload = {
            age: parseInt(form.age.value) || 0,
            sex: parseInt(form.sex.value) || 0,
            cp: parseInt(form.cp.value) || 0,
            trestbps: parseInt(form.trestbps.value) || 0,
            chol: parseInt(form.chol.value) || 0,
            fbs: parseInt(form.fbs.value) || 0,
            restecg: parseInt(form.restecg.value) || 0,
            thalach: parseInt(form.thalach.value) || 0,
            exang: parseInt(form.exang.value) || 0,
            oldpeak: parseFloat(form.oldpeak.value) || 0,
            slope: parseInt(form.slope.value) || 0,
            ca: parseInt(form.ca.value) || 0,
            thal: parseInt(form.thal.value) || 0
        };

        // Validate minimum fields
        if (!payload.age || !payload.trestbps) {
            showFlash('请至少填写年龄和收缩压', 'warning');
            return;
        }

        // Disable button
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<span class="spinner"></span> 预测中...';

        apiPost('/prediction/predict', payload)
            .then(function (data) {
                displayResults(data);
            })
            .catch(function (err) {
                console.error('Prediction failed:', err);
                showFlash('预测请求失败，请稍后重试', 'error');
            })
            .finally(function () {
                submitBtn.disabled = false;
                submitBtn.innerHTML = '<i class="fas fa-search"></i> 预测';
            });
    });

    /* ---- Display Prediction Results ---- */
    function displayResults(data) {
        if (!resultsSection) return;
        resultsSection.classList.remove('hidden');

        var diseases = [
            { key: 'hypertension', name: '高血压', icon: 'fa-heartbeat' },
            { key: 'coronary',     name: '冠心病', icon: 'fa-heart' },
            { key: 'arrhythmia',   name: '心律失常', icon: 'fa-wave-square' }
        ];

        var container = resultsSection.querySelector('.prediction-results');
        if (!container) return;
        container.innerHTML = '';

        diseases.forEach(function (disease) {
            var result = data[disease.key];
            if (!result) return;

            var prob = result.probability || 0;
            var percent = (prob * 100).toFixed(1);
            var level = 'low';
            var levelText = '低风险';
            if (result.risk_level === '高风险') { level = 'high'; levelText = '高风险'; }
            else if (result.risk_level === '中风险') { level = 'medium'; levelText = '中风险'; }

            var card = document.createElement('div');
            card.className = 'risk-card';
            card.innerHTML =
                '<div class="risk-icon"><i class="fas ' + disease.icon + '" style="color:' +
                (level === 'high' ? '#e53e3e' : level === 'medium' ? '#dd6b20' : '#38a169') + '"></i></div>' +
                '<div class="risk-title">' + disease.name + '</div>' +
                '<div class="risk-level ' + level + '">' + levelText + '</div>' +
                '<div class="risk-probability ' + level + '">' + percent + '%</div>' +
                '<div class="progress-bar-track">' +
                '  <div class="progress-bar-fill ' + level + '" data-width="' + percent + '"></div>' +
                '</div>' +
                '<div class="risk-method">预测方式: ' + (result.method === 'model' ? '机器学习模型' : '规则引擎') + '</div>';

            container.appendChild(card);

            // Animate progress bar
            requestAnimationFrame(function () {
                requestAnimationFrame(function () {
                    var bar = card.querySelector('.progress-bar-fill');
                    if (bar) bar.style.width = bar.getAttribute('data-width') + '%';
                });
            });
        });

        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    /* ---- Load Model Info ---- */
    if (modelInfoSection) {
        apiGet('/prediction/model-info')
            .then(function (data) {
                renderModelInfo(data);
            })
            .catch(function (err) {
                console.error('Model info load failed:', err);
            });
    }

    function renderModelInfo(data) {
        var container = modelInfoSection.querySelector('.model-info-grid');
        if (!container) return;

        var diseases = [
            { key: 'hypertension', name: '高血压' },
            { key: 'coronary',     name: '冠心病' },
            { key: 'arrhythmia',   name: '心律失常' }
        ];

        container.innerHTML = '';
        diseases.forEach(function (d) {
            var info = (data[d.key] && data[d.key].random_forest) || data[d.key] || {};
            if (!info) return;
            var accuracy  = info.accuracy  !== undefined ? (info.accuracy * 100).toFixed(1) + '%' : '-';
            var precision = info.precision !== undefined ? (info.precision * 100).toFixed(1) + '%' : '-';
            var recall    = info.recall    !== undefined ? (info.recall * 100).toFixed(1) + '%' : '-';
            var f1        = info.f1_score  !== undefined ? (info.f1_score * 100).toFixed(1) + '%' : '-';

            var card = document.createElement('div');
            card.className = 'model-metric-card';
            card.innerHTML =
                '<div class="metric-label">' + d.name + '模型</div>' +
                '<div style="margin:8px 0">' +
                '  <span class="badge ' + (info.model_loaded ? 'badge-green' : 'badge-orange') + '">' +
                     (info.model_loaded ? '已加载' : '规则引擎') +
                '  </span>' +
                '</div>' +
                '<div style="text-align:left;font-size:12px;color:#718096;line-height:2">' +
                '  准确率: <strong style="color:#2d3748">' + accuracy + '</strong><br/>' +
                '  精确率: <strong style="color:#2d3748">' + precision + '</strong><br/>' +
                '  召回率: <strong style="color:#2d3748">' + recall + '</strong><br/>' +
                '  F1分数: <strong style="color:#2d3748">' + f1 + '</strong>' +
                '</div>';

            container.appendChild(card);
        });
    }
});

// 生成临床报告
function generateReport() {
    var formData = getFormData();
    
    fetch('/prediction/generate-report', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(formData)
    })
    .then(function(r) { return r.json(); })
    .then(function(report) {
        displayReport(report);
    })
    .catch(function(err) {
        alert('报告生成失败: ' + err.message);
    });
}

function getFormData() {
    var form = document.getElementById('predictionForm');
    var data = {};
    var inputs = form.querySelectorAll('input, select');
    inputs.forEach(function(input) {
        data[input.name] = input.value;
    });
    return data;
}

function displayReport(report) {
    var container = document.getElementById('reportContent');
    var html = '<div style="border:2px solid #1a365d;padding:20px;border-radius:8px;">';
    html += '<h2 style="text-align:center;color:#1a365d;">心内科疾病风险评估报告</h2>';
    html += '<p style="text-align:center;color:#718096;">报告编号: ' + report.report_id + '</p>';
    html += '<p style="text-align:center;color:#718096;">生成时间: ' + report.generated_at + '</p>';
    html += '<hr style="margin:15px 0;border-color:#e2e8f0;">';
    
    html += '<h3 style="color:#1a365d;">一、患者信息</h3>';
    html += '<p>年龄: ' + report.patient_info.age + '岁 | 性别: ' + report.patient_info.sex + '</p>';
    html += '<p>收缩压: ' + report.patient_info.bp + ' mmHg | 胆固醇: ' + report.patient_info.cholesterol + ' mg/dL</p>';
    
    html += '<h3 style="color:#1a365d;margin-top:15px;">二、风险评估</h3>';
    report.risk_assessment.forEach(function(item) {
        html += '<p>• ' + item + '</p>';
    });
    
    html += '<h3 style="color:#1a365d;margin-top:15px;">三、医学建议</h3>';
    report.recommendations.forEach(function(item) {
        html += '<p>• ' + item + '</p>';
    });
    
    html += '<hr style="margin:15px 0;border-color:#e2e8f0;">';
    html += '<p style="color:#e53e3e;font-size:12px;">⚠️ ' + report.disclaimer + '</p>';
    html += '</div>';
    
    container.innerHTML = html;
    document.getElementById('clinicalReport').classList.remove('hidden');
    document.getElementById('clinicalReport').scrollIntoView({behavior: 'smooth'});
}
