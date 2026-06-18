/**
 * Dashboard Page - ECharts Initialization
 */
document.addEventListener('DOMContentLoaded', function () {
    if (!document.getElementById('diseaseChart')) return;

    var diseaseChart = echarts.init(document.getElementById('diseaseChart'));
    var genderChart  = echarts.init(document.getElementById('genderChart'));

    // Disease Distribution Bar Chart
    apiGet('/analysis/api/disease-distribution')
        .then(function (data) {
            diseaseChart.setOption({
                tooltip: {
                    trigger: 'axis',
                    axisPointer: { type: 'shadow' }
                },
                grid: { left: '3%', right: '4%', bottom: '3%', top: '15%', containLabel: true },
                xAxis: {
                    type: 'category',
                    data: data.labels || [],
                    axisLabel: { color: '#4a5568', fontSize: 12 },
                    axisLine: { lineStyle: { color: '#e2e8f0' } }
                },
                yAxis: {
                    type: 'value',
                    axisLabel: { color: '#718096', fontSize: 12 },
                    splitLine: { lineStyle: { color: '#edf2f7' } }
                },
                series: [{
                    type: 'bar',
                    data: (data.values || []).map(function (v, i) {
                        return {
                            value: v,
                            itemStyle: {
                                color: i === 0 ? '#38a169' : '#e53e3e',
                                borderRadius: [4, 4, 0, 0]
                            }
                        };
                    }),
                    barWidth: '40%',
                    label: {
                        show: true,
                        position: 'top',
                        color: '#4a5568',
                        fontSize: 13,
                        fontWeight: 600
                    }
                }]
            });
        })
        .catch(function (err) {
            console.error('Disease chart load failed:', err);
        });

    // Gender Pie Chart
    apiGet('/analysis/api/gender-distribution')
        .then(function (data) {
            genderChart.setOption({
                tooltip: {
                    trigger: 'item',
                    formatter: '{b}: {c} ({d}%)'
                },
                legend: {
                    bottom: 10,
                    left: 'center',
                    textStyle: { color: '#4a5568', fontSize: 12 }
                },
                series: [{
                    type: 'pie',
                    radius: ['40%', '65%'],
                    center: ['50%', '45%'],
                    avoidLabelOverlap: true,
                    itemStyle: { borderRadius: 6, borderColor: '#fff', borderWidth: 2 },
                    label: {
                        show: true,
                        formatter: '{b}\n{d}%',
                        fontSize: 12,
                        color: '#4a5568'
                    },
                    data: (data.labels || []).map(function (label, i) {
                        return {
                            name: label,
                            value: (data.values || [])[i] || 0,
                            itemStyle: { color: i === 0 ? '#e53e3e' : '#2b6cb0' }
                        };
                    })
                }]
            });
        })
        .catch(function (err) {
            console.error('Gender chart load failed:', err);
        });

    // Responsive resize
    window.addEventListener('resize', function () {
        diseaseChart.resize();
        genderChart.resize();
    });
});
