/**
 * Analysis Page - All ECharts
 * Medical System Unified Color Palette
 */
document.addEventListener('DOMContentLoaded', function () {
    if (!document.getElementById('diseaseChart')) return;

    var chartInstances = {};

    /* ---- Medical Color Palette ---- */
    var colors = ['#2b6cb0', '#38a169', '#dd6b20', '#e53e3e', '#805ad5', '#d69e2e', '#1a365d'];
    var medicalColors = {
        primary: '#2b6cb0',    /* 医疗蓝 - 主色 */
        success: '#38a169',    /* 健康绿 */
        warning: '#dd6b20',    /* 警告橙 */
        danger: '#e53e3e',     /* 危险红 */
        purple: '#805ad5',     /* 辅助紫 */
        gold: '#d69e2e',       /* 金色 */
        dark: '#1a365d'        /* 深蓝 */
    };

    function initChart(id) {
        var el = document.getElementById(id);
        if (!el) return null;
        var chart = echarts.init(el);
        chartInstances[id] = chart;
        // Show chart and hide skeleton
        el.style.display = '';
        var skeleton = el.previousElementSibling;
        if (skeleton && skeleton.classList.contains('skeleton')) {
            skeleton.style.display = 'none';
        }
        return chart;
    }

    /* ---- 1. Disease Distribution Bar ---- */
    (function () {
        var chart = initChart('diseaseChart');
        if (!chart) return;
        apiGet('/analysis/api/disease-distribution').then(function (data) {
            chart.setOption({
                tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
                grid: { left: '3%', right: '4%', bottom: '3%', top: '12%', containLabel: true },
                xAxis: {
                    type: 'category',
                    data: data.labels || [],
                    axisLabel: { color: '#4a5568', fontSize: 12 },
                    axisLine: { lineStyle: { color: '#e2e8f0' } }
                },
                yAxis: {
                    type: 'value',
                    axisLabel: { color: '#718096' },
                    splitLine: { lineStyle: { color: '#edf2f7' } }
                },
                series: [{
                    type: 'bar',
                    barWidth: '45%',
                    data: (data.values || []).map(function (v, i) {
                        return {
                            value: v,
                            itemStyle: {
                                color: i === 0 ? medicalColors.success : medicalColors.danger,
                                borderRadius: [4, 4, 0, 0]
                            }
                        };
                    }),
                    label: { show: true, position: 'top', fontWeight: 600, color: '#4a5568' }
                }]
            });
        });
    })();

    /* ---- 2. Gender Pie ---- */
    (function () {
        var chart = initChart('genderChart');
        if (!chart) return;
        apiGet('/analysis/api/gender-distribution').then(function (data) {
            chart.setOption({
                tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
                legend: { bottom: 10, textStyle: { color: '#4a5568' } },
                series: [{
                    type: 'pie',
                    radius: ['40%', '65%'],
                    center: ['50%', '45%'],
                    itemStyle: { borderRadius: 6, borderColor: '#fff', borderWidth: 2 },
                    label: { show: true, formatter: '{b}\n{d}%', fontSize: 12 },
                    data: (data.labels || []).map(function (label, i) {
                        return {
                            name: label,
                            value: (data.values || [])[i] || 0,
                            itemStyle: { color: i === 0 ? medicalColors.danger : medicalColors.primary }
                        };
                    })
                }]
            });
        });
    })();

    /* ---- 3. Age Distribution Pie ---- */
    (function () {
        var chart = initChart('ageChart');
        if (!chart) return;
        apiGet('/analysis/api/age-distribution').then(function (data) {
            chart.setOption({
                tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
                legend: { bottom: 10, textStyle: { color: '#4a5568' } },
                series: [{
                    type: 'pie',
                    radius: '60%',
                    center: ['50%', '45%'],
                    itemStyle: { borderRadius: 6, borderColor: '#fff', borderWidth: 2 },
                    label: { show: true, formatter: '{b}\n{d}%', fontSize: 11 },
                    data: (data.labels || []).map(function (label, i) {
                        return {
                            name: label,
                            value: (data.values || [])[i] || 0,
                            itemStyle: { color: colors[i % colors.length] }
                        };
                    })
                }]
            });
        });
    })();

    /* ---- 4. Severity Pie ---- */
    (function () {
        var chart = initChart('severityChart');
        if (!chart) return;
        apiGet('/analysis/api/severity-distribution').then(function (data) {
            var severityColors = { '轻度': medicalColors.success, '中度': medicalColors.warning, '重度': medicalColors.danger, '未分级': '#a0aec0' };
            chart.setOption({
                tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
                legend: { bottom: 10, textStyle: { color: '#4a5568' } },
                series: [{
                    type: 'pie',
                    radius: ['40%', '65%'],
                    center: ['50%', '45%'],
                    roseType: 'area',
                    itemStyle: { borderRadius: 6, borderColor: '#fff', borderWidth: 2 },
                    label: { show: true, formatter: '{b}\n{d}%', fontSize: 11 },
                    data: (data.labels || []).map(function (label) {
                        return {
                            name: label,
                            value: (data.values || [])[data.labels.indexOf(label)] || 0,
                            itemStyle: { color: severityColors[label] || '#718096' }
                        };
                    })
                }]
            });
        });
    })();

    /* ---- 5. BP-Age Scatter ---- */
    (function () {
        var chart = initChart('bpAgeChart');
        if (!chart) return;
        apiGet('/analysis/api/bp-age').then(function (data) {
            chart.setOption({
                tooltip: {
                    trigger: 'item',
                    formatter: function (p) {
                        return p.seriesName + '<br/>年龄: ' + p.value[0] + '<br/>收缩压: ' + p.value[1];
                    }
                },
                legend: {
                    data: ['健康', '患病'],
                    bottom: 10,
                    textStyle: { color: '#4a5568' }
                },
                grid: { left: '3%', right: '4%', bottom: '15%', top: '8%', containLabel: true },
                xAxis: {
                    name: '年龄',
                    nameTextStyle: { color: '#718096' },
                    axisLabel: { color: '#718096' },
                    splitLine: { lineStyle: { color: '#edf2f7' } }
                },
                yAxis: {
                    name: '收缩压(mmHg)',
                    nameTextStyle: { color: '#718096' },
                    axisLabel: { color: '#718096' },
                    splitLine: { lineStyle: { color: '#edf2f7' } }
                },
                series: [
                    {
                        name: '健康',
                        type: 'scatter',
                        symbolSize: 8,
                        itemStyle: { color: medicalColors.success, opacity: 0.6 },
                        data: (data.healthy || []).map(function (d) { return [d.x, d.y]; })
                    },
                    {
                        name: '患病',
                        type: 'scatter',
                        symbolSize: 8,
                        itemStyle: { color: medicalColors.danger, opacity: 0.6 },
                        data: (data.sick || []).map(function (d) { return [d.x, d.y]; })
                    }
                ]
            });
        });
    })();

    /* ---- 6. Cholesterol Distribution Bar ---- */
    (function () {
        var chart = initChart('cholesterolChart');
        if (!chart) return;
        apiGet('/analysis/api/cholesterol-distribution').then(function (data) {
            chart.setOption({
                tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
                grid: { left: '3%', right: '4%', bottom: '3%', top: '12%', containLabel: true },
                xAxis: {
                    type: 'category',
                    data: data.labels || [],
                    axisLabel: { color: '#4a5568', fontSize: 12 },
                    axisLine: { lineStyle: { color: '#e2e8f0' } }
                },
                yAxis: {
                    type: 'value',
                    axisLabel: { color: '#718096' },
                    splitLine: { lineStyle: { color: '#edf2f7' } }
                },
                series: [{
                    type: 'bar',
                    barWidth: '45%',
                    data: (data.values || []).map(function (v, i) {
                        var barColors = [medicalColors.success, medicalColors.primary, medicalColors.danger];
                        return {
                            value: v,
                            itemStyle: {
                                color: barColors[i] || '#718096',
                                borderRadius: [4, 4, 0, 0]
                            }
                        };
                    }),
                    label: { show: true, position: 'top', fontWeight: 600, color: '#4a5568' }
                }]
            });
        });
    })();

    /* ---- 7. Indicator Correlation Line Chart ---- */
    (function () {
        var chart = initChart('correlationChart');
        if (!chart) return;
        var indicators = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak'];
        var indicatorNames = ['年龄', '收缩压', '胆固醇', '最大心率', 'ST段压低'];
        var promises = indicators.map(function(ind) {
            return apiGet('/analysis/api/correlation/' + ind).then(function(data) {
                var sickValues = data.sick || [];
                var avg = sickValues.length > 0 ? sickValues.reduce(function(a,b){return a+b}, 0) / sickValues.length : 0;
                return { indicator: ind, avg: avg };
            });
        });
        Promise.all(promises).then(function(results) {
            chart.setOption({
                tooltip: { trigger: 'axis' },
                legend: { data: ['患病组均值'], bottom: 10, textStyle: { color: '#4a5568' } },
                grid: { left: '3%', right: '4%', bottom: '15%', top: '12%', containLabel: true },
                xAxis: { type: 'category', data: indicatorNames, axisLabel: { color: '#4a5568', fontSize: 12 } },
                yAxis: { type: 'value', name: '均值', nameTextStyle: { color: '#718096' }, axisLabel: { color: '#718096' }, splitLine: { lineStyle: { color: '#edf2f7' } } },
                series: [{
                    name: '患病组均值', type: 'line', smooth: true, symbol: 'circle', symbolSize: 8,
                    itemStyle: { color: medicalColors.danger }, lineStyle: { width: 3, color: medicalColors.danger },
                    areaStyle: { color: { type: 'linear', x: 0, y: 0, x2: 0, y2: 1, colorStops: [{offset: 0, color: 'rgba(229,62,62,0.3)'}, {offset: 1, color: 'rgba(229,62,62,0.02)'}] } },
                    data: results.map(function(r) { return r.avg.toFixed(1); }),
                    label: { show: true, position: 'top', formatter: '{c}', fontWeight: 600, color: '#4a5568' }
                }]
            });
        });
    })();

    /* ---- Responsive Resize ---- */
    window.addEventListener('resize', function () {
        Object.keys(chartInstances).forEach(function (key) {
            if (chartInstances[key]) chartInstances[key].resize();
        });
    });
});
