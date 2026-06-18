/**
 * Medical Data Analysis System - Global JavaScript
 */
document.addEventListener('DOMContentLoaded', function () {
    initFlashMessages();
    initDeleteConfirmations();
    initSidebarToggle();
    initButtonFeedback();
    initFormValidation();
    initTableSorting();
});
/* ============================================================
   Button Loading Feedback
   ============================================================ */
function initButtonFeedback() {
    document.addEventListener('submit', function(e) {
        var form = e.target;
        var submitBtn = form.querySelector('button[type="submit"]');
        if (submitBtn && !submitBtn.classList.contains('loading')) {
            submitBtn.classList.add('loading');
            submitBtn.dataset.originalText = submitBtn.innerHTML;
            submitBtn.innerHTML = '<span class="spinner"></span> 处理中...';
            // Re-enable after 5 seconds as safety net
            setTimeout(function() {
                submitBtn.classList.remove('loading');
                if (submitBtn.dataset.originalText) {
                    submitBtn.innerHTML = submitBtn.dataset.originalText;
                }
            }, 5000);
        }
    });
}


/* ============================================================
   Flash Messages - Auto-dismiss after 5 seconds
   ============================================================ */
function initFlashMessages() {
    const messages = document.querySelectorAll('.flash-message');
    messages.forEach(function (msg) {
        // Close button
        var closeBtn = msg.querySelector('.flash-close');
        if (closeBtn) {
            closeBtn.addEventListener('click', function () {
                dismissFlash(msg);
            });
        }
        // Auto dismiss
        setTimeout(function () {
            dismissFlash(msg);
        }, 5000);
    });
}

function dismissFlash(el) {
    if (!el || el.classList.contains('hiding')) return;
    el.classList.add('hiding');
    setTimeout(function () {
        if (el.parentNode) el.parentNode.removeChild(el);
    }, 300);
}

/* Show a flash message programmatically */
function showFlash(message, type) {
    type = type || 'info';
    var container = document.querySelector('.flash-messages');
    if (!container) {
        container = document.createElement('div');
        container.className = 'flash-messages';
        document.body.appendChild(container);
    }
    var icons = {
        success: 'fa-check-circle',
        error: 'fa-exclamation-circle',
        warning: 'fa-exclamation-triangle',
        info: 'fa-info-circle'
    };
    var el = document.createElement('div');
    el.className = 'flash-message ' + type;
    el.innerHTML =
        '<i class="fas ' + (icons[type] || icons.info) + '"></i>' +
        '<span>' + escapeHtml(message) + '</span>' +
        '<button class="flash-close">&times;</button>';
    container.appendChild(el);
    el.querySelector('.flash-close').addEventListener('click', function () {
        dismissFlash(el);
    });
    setTimeout(function () {
        dismissFlash(el);
    }, 5000);
}

/* ============================================================
   Delete Confirmation Dialog
   ============================================================ */
function initDeleteConfirmations() {
    document.addEventListener('click', function (e) {
        var btn = e.target.closest('[data-confirm-delete]');
        if (!btn) return;
        e.preventDefault();
        var message = btn.getAttribute('data-confirm-delete') || '确定要删除该记录吗？此操作不可撤销。';
        showConfirmDialog({
            title: '确认删除',
            message: message,
            confirmText: '删除',
            cancelText: '取消',
            icon: 'danger',
            onConfirm: function () {
                var form = btn.closest('form');
                if (form) {
                    form.submit();
                } else {
                    var href = btn.getAttribute('href');
                    if (href) window.location.href = href;
                }
            }
        });
    });
}

function showConfirmDialog(opts) {
    var overlay = document.createElement('div');
    overlay.className = 'modal-overlay active';
    overlay.innerHTML =
        '<div class="modal">' +
        '  <div class="modal-header">' +
        '    <div class="modal-icon ' + (opts.icon || 'warning') + '">' +
        '      <i class="fas ' + (opts.icon === 'danger' ? 'fa-trash-alt' : 'fa-exclamation-triangle') + '"></i>' +
        '    </div>' +
        '    <h3>' + escapeHtml(opts.title || '确认操作') + '</h3>' +
        '  </div>' +
        '  <div class="modal-body">' + escapeHtml(opts.message) + '</div>' +
        '  <div class="modal-footer">' +
        '    <button class="btn btn-secondary dialog-cancel">' + escapeHtml(opts.cancelText || '取消') + '</button>' +
        '    <button class="btn btn-danger dialog-confirm">' + escapeHtml(opts.confirmText || '确定') + '</button>' +
        '  </div>' +
        '</div>';
    document.body.appendChild(overlay);

    overlay.querySelector('.dialog-cancel').addEventListener('click', function () {
        document.body.removeChild(overlay);
    });
    overlay.querySelector('.dialog-confirm').addEventListener('click', function () {
        document.body.removeChild(overlay);
        if (typeof opts.onConfirm === 'function') opts.onConfirm();
    });
    overlay.addEventListener('click', function (e) {
        if (e.target === overlay) document.body.removeChild(overlay);
    });
}

/* ============================================================
   Sidebar Toggle (mobile)
   ============================================================ */
function initSidebarToggle() {
    var toggle = document.querySelector('.menu-toggle');
    var sidebar = document.querySelector('.sidebar');
    if (!toggle || !sidebar) return;
    toggle.addEventListener('click', function () {
        sidebar.classList.toggle('open');
    });
    // Close sidebar on overlay click
    document.addEventListener('click', function (e) {
        if (e.target.classList.contains('sidebar-overlay')) {
            sidebar.classList.remove('open');
        }
    });
}

/* ============================================================
   AJAX Helper
   ============================================================ */
function apiGet(url) {
    return fetch(url, {
        method: 'GET',
        headers: { 'Accept': 'application/json' },
        credentials: 'same-origin'
    }).then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
    });
}

function apiPost(url, data) {
    return fetch(url, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        },
        credentials: 'same-origin',
        body: JSON.stringify(data)
    }).then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
    });
}

/* ============================================================
   Form Validation Helpers
   ============================================================ */
function validateRequired(formEl) {
    var fields = formEl.querySelectorAll('[required]');
    var valid = true;
    fields.forEach(function (field) {
        if (!field.value || !field.value.trim()) {
            field.style.borderColor = '#e53e3e';
            valid = false;
        } else {
            field.style.borderColor = '';
        }
    });
    return valid;
}

function validateNumber(value, min, max) {
    var num = parseFloat(value);
    if (isNaN(num)) return false;
    if (min !== undefined && num < min) return false;
    if (max !== undefined && num > max) return false;
    return true;
}

/* ============================================================
   Utilities
   ============================================================ */
function escapeHtml(str) {
    if (!str) return '';
    var div = document.createElement('div');
    div.appendChild(document.createTextNode(str));
    return div.innerHTML;
}

function formatPercent(val) {
    return (val * 100).toFixed(1) + '%';
}

/* ============================================================
   Data Masking - Patient Privacy Protection
   ============================================================ */
function maskPhone(phone) {
    if (!phone || phone.length < 7) return phone || '-';
    return phone.substring(0, 3) + '****' + phone.substring(phone.length - 4);
}

function initFormValidation() {
    document.addEventListener('blur', function(e) {
        var field = e.target;
        if (!field.classList.contains('form-control')) return;
        var value = field.value.trim();
        var name = field.name || '';
        var error = '';
        
        if (field.required && !error) error = '此字段为必填项';
        if (name === 'age' && value && (parseInt(value) < 0 || parseInt(value) > 150)) error = '年龄应在0-150之间';
        if (name === 'trestbps' && value && (parseInt(value) < 60 || parseInt(value) > 300)) error = '收缩压应在60-300mmHg';
        if (name === 'chol' && value && (parseInt(value) < 50 || parseInt(value) > 600)) error = '胆固醇应在50-600mg/dL';
        if (name === 'thalach' && value && (parseInt(value) < 30 || parseInt(value) > 250)) error = '心率应在30-250次/分';
        
        field.style.borderColor = error ? 'var(--danger)' : (value ? 'var(--success)' : '');
        var ex = field.parentNode.querySelector('.field-error');
        if (ex) ex.remove();
        if (error) {
            var div = document.createElement('div');
            div.className = 'field-error';
            div.style.cssText = 'color:var(--danger);font-size:11px;margin-top:4px;';
            div.textContent = error;
            field.parentNode.appendChild(div);
        }
    }, true);
}

function initTableSorting() {
    document.querySelectorAll('table.data-table thead th').forEach(function(th, index) {
        th.style.cursor = 'pointer';
        th.style.userSelect = 'none';
        th.title = '点击排序';
        
        th.addEventListener('click', function() {
            var table = th.closest('table');
            var tbody = table.querySelector('tbody');
            var rows = Array.from(tbody.querySelectorAll('tr'));
            var isAsc = th.dataset.sort !== 'asc';
            
            rows.sort(function(a, b) {
                var aVal = a.cells[index] ? a.cells[index].textContent.trim() : '';
                var bVal = b.cells[index] ? b.cells[index].textContent.trim() : '';
                var aNum = parseFloat(aVal);
                var bNum = parseFloat(bVal);
                
                if (!isNaN(aNum) && !isNaN(bNum)) {
                    return isAsc ? aNum - bNum : bNum - aNum;
                }
                return isAsc ? aVal.localeCompare(bVal) : bVal.localeCompare(aVal);
            });
            
            // Reset all headers
            table.querySelectorAll('th').forEach(function(h) {
                delete h.dataset.sort;
                h.querySelector('.sort-icon')?.remove();
            });
            
            // Set current header
            th.dataset.sort = isAsc ? 'asc' : 'desc';
            var icon = document.createElement('span');
            icon.className = 'sort-icon';
            icon.textContent = isAsc ? ' ↑' : ' ↓';
            icon.style.color = 'var(--primary-500)';
            th.appendChild(icon);
            
            // Re-render rows
            rows.forEach(function(row) { tbody.appendChild(row); });
        });
    });
}
