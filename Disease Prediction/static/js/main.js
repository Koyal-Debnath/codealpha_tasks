/**
 * MedPredict AI — Multi-Dataset Frontend Controller
 * Manages dataset switching, dynamic form generation,
 * prediction calls, and chart rendering.
 */

// ── State ──────────────────────────────────────────────────────────────────
let activeDataset   = null;
let metadata        = {};     // metadata per dataset key
let activeGroupTab  = null;
let benchmarkChart  = null;
let presets         = {};

// ── Theme Config ───────────────────────────────────────────────────────────
const THEME_ACCENTS = {
    teal:   { accent: '#00d4aa', glow: 'rgba(0,212,170,0.35)' },
    red:    { accent: '#ff6b6b', glow: 'rgba(255,107,107,0.35)' },
    purple: { accent: '#a78bfa', glow: 'rgba(167,139,250,0.35)' }
};

// ── Initialise ──────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    // Determine first dataset key from the tab buttons
    const firstTab = document.querySelector('.dataset-tab');
    if (firstTab) {
        switchDataset(firstTab.dataset.key);
    }
});

// ── Dataset Switching ───────────────────────────────────────────────────────
async function switchDataset(key) {
    if (activeDataset === key) return;
    activeDataset = key;

    // Update active tab
    document.querySelectorAll('.dataset-tab').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.key === key);
    });

    // Fetch metadata
    try {
        const res = await fetch(`/api/metadata/${key}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        metadata[key] = data;

        // Apply theme
        applyTheme(data.color_theme);

        // Update banner
        updateBanner(data);

        // Rebuild form
        buildForm(data);

        // Update model accuracy tags
        updateModelTags(data.benchmarks);

        // Update chart
        renderBenchmarkChart(data.benchmarks, data.color_theme);

        // Reset results panel
        resetResults();

        // Store presets
        presets = data.presets;

    } catch (err) {
        console.error('Failed to load metadata:', err);
    }
}

function applyTheme(theme) {
    document.body.setAttribute('data-theme', theme);
}

function updateBanner(data) {
    document.getElementById('banner-icon').textContent = data.icon;
    document.getElementById('banner-title').textContent = data.label;
    document.getElementById('banner-desc').textContent = data.description || '';

    const posBtn = document.getElementById('btn-positive-label');
    const negBtn = document.getElementById('btn-negative-label');
    if (posBtn) posBtn.textContent = `${data.positive_label} Sample`;
    if (negBtn) negBtn.textContent = `${data.negative_label} Sample`;
}

// ── Form Builder ────────────────────────────────────────────────────────────
function buildForm(data) {
    const tabsContainer   = document.getElementById('feature-tabs');
    const panelsContainer = document.getElementById('feature-panels');
    const countBadge      = document.getElementById('feature-count-badge');

    tabsContainer.innerHTML   = '';
    panelsContainer.innerHTML = '';

    countBadge.textContent = `${data.features.length} Features`;

    const groups     = data.groups;
    const stats      = data.stats;
    const featureMeta = data.feature_meta || {};
    const groupNames  = Object.keys(groups);

    groupNames.forEach((groupName, idx) => {
        const panelId = `panel-${sanitizeId(groupName)}`;
        const isFirst = idx === 0;

        // Tab button
        const tabBtn = document.createElement('button');
        tabBtn.type       = 'button';
        tabBtn.className  = `tab-btn${isFirst ? ' active' : ''}`;
        tabBtn.textContent = groupName;
        tabBtn.dataset.panel = panelId;
        tabBtn.onclick    = () => switchFeatureTab(tabBtn);
        tabsContainer.appendChild(tabBtn);

        // Tab panel
        const panel = document.createElement('div');
        panel.id        = panelId;
        panel.className = `tab-content${isFirst ? ' active' : ''}`;

        const grid = document.createElement('div');
        grid.className = 'form-grid';

        groups[groupName].forEach(feature => {
            const featureStats = stats[feature] || {};
            const meta  = featureMeta[feature] || {};
            const mean  = featureStats.mean != null ? featureStats.mean : 0;
            const min   = featureStats.min  != null ? featureStats.min  : 0;
            const max   = featureStats.max  != null ? featureStats.max  : 1;

            const isCategorical = meta.type === 'categorical' && meta.options;
            const group = document.createElement('div');
            group.className = 'form-group';

            // ── Label row: icon + label + unit badge ──────────────────────
            const labelRow = document.createElement('div');
            labelRow.className = 'label-row';

            const iconSpan = document.createElement('span');
            iconSpan.className = 'feat-icon';
            iconSpan.textContent = meta.icon || '🔢';

            const labelEl = document.createElement('label');
            labelEl.htmlFor    = `field-${sanitizeId(feature)}`;
            labelEl.textContent = meta.label || formatFeatureName(feature);
            labelEl.title       = meta.description || feature;

            if (meta.unit) {
                const unitBadge = document.createElement('span');
                unitBadge.className   = 'unit-badge';
                unitBadge.textContent = meta.unit;
                labelRow.append(iconSpan, labelEl, unitBadge);
            } else {
                labelRow.append(iconSpan, labelEl);
            }

            // ── Input: select (categorical) or number ─────────────────────
            let inputEl;
            if (isCategorical) {
                inputEl = document.createElement('select');
                inputEl.id   = `field-${sanitizeId(feature)}`;
                inputEl.name = feature;
                inputEl.className = 'form-select';
                Object.entries(meta.options).forEach(([val, label]) => {
                    const opt = document.createElement('option');
                    opt.value       = val;
                    opt.textContent = `${val} — ${label}`;
                    if (parseFloat(val) === Math.round(mean)) opt.selected = true;
                    inputEl.appendChild(opt);
                });
            } else {
                inputEl = document.createElement('input');
                inputEl.type        = 'number';
                inputEl.step        = 'any';
                inputEl.id          = `field-${sanitizeId(feature)}`;
                inputEl.name        = feature;
                inputEl.value       = parseFloat(mean).toFixed(
                    String(mean).includes('.') ? Math.min(4, (String(mean).split('.')[1]||'').length) : 2
                );
                inputEl.placeholder = parseFloat(mean).toFixed(2);
                inputEl.min         = min;
                inputEl.max         = max;
            }

            // ── Hint: description + normal range ─────────────────────────
            const hintEl = document.createElement('span');
            hintEl.className = 'form-hint';
            if (meta.normal) {
                hintEl.innerHTML = `<span class="hint-normal">${meta.normal}</span>`;
            } else {
                hintEl.textContent = `Range: ${parseFloat(min).toFixed(2)} – ${parseFloat(max).toFixed(2)}`;
            }

            group.append(labelRow, inputEl, hintEl);
            grid.appendChild(group);
        });

        panel.appendChild(grid);
        panelsContainer.appendChild(panel);
    });

    activeGroupTab = groupNames[0] || null;
}

function switchFeatureTab(tabBtn) {
    // Deactivate all
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(p => p.classList.remove('active'));

    tabBtn.classList.add('active');
    const panel = document.getElementById(tabBtn.dataset.panel);
    if (panel) {
        panel.classList.add('active');
        panel.classList.add('fade-in');
    }
}

// ── Presets ─────────────────────────────────────────────────────────────────
function loadPreset(type) {
    if (!presets || !activeDataset) return;
    const sample = presets[type];
    if (!sample) return;

    Object.entries(sample).forEach(([feature, value]) => {
        const input = document.getElementById(`field-${sanitizeId(feature)}`);
        if (input) input.value = typeof value === 'number' ? value.toFixed(6) : value;
    });
}

// ── Prediction ──────────────────────────────────────────────────────────────
async function handleFormSubmit(e) {
    e.preventDefault();
    if (!activeDataset) return;

    const submitBtn = document.getElementById('submit-btn');
    const btnText   = submitBtn.querySelector('.btn-text');
    const spinner   = submitBtn.querySelector('.spinner');

    // Loading state
    btnText.style.display  = 'none';
    spinner.style.display  = 'inline-block';
    submitBtn.disabled     = true;

    // Collect form data
    const formData = {};
    const inputs = document.querySelectorAll('#prediction-form input[name]');
    inputs.forEach(inp => {
        formData[inp.name] = parseFloat(inp.value) || 0;
    });

    try {
        const res = await fetch(`/api/predict/${activeDataset}`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify(formData)
        });
        const result = await res.json();

        if (result.status === 'success') {
            displayResults(result);
        } else {
            alert('Prediction error: ' + (result.message || 'Unknown error'));
        }
    } catch (err) {
        alert('Network error: ' + err.message);
    } finally {
        btnText.style.display  = 'inline-flex';
        spinner.style.display  = 'none';
        submitBtn.disabled     = false;
    }
}

// ── Results Display ──────────────────────────────────────────────────────────
function displayResults(result) {
    const placeholder = document.getElementById('result-placeholder');
    const content     = document.getElementById('result-content');
    const meta        = metadata[activeDataset] || {};

    placeholder.style.display = 'none';
    content.style.display     = 'block';
    content.classList.add('fade-in');

    const isPositive = result.diagnosis === result.positive_label;

    // Diagnosis title
    const titleEl = document.getElementById('diagnosis-title');
    titleEl.textContent = result.diagnosis;
    titleEl.style.color = isPositive ? '#ff4d6d' : 'var(--accent)';

    // Risk badge
    const badge = document.getElementById('risk-badge');
    badge.textContent = isPositive ? 'High Risk' : 'Low Risk';
    badge.className   = `risk-badge ${isPositive ? 'high' : 'low'}`;

    // Labels
    document.getElementById('negative-label-text').textContent =
        `${result.negative_label} Probability`;
    document.getElementById('positive-label-text').textContent =
        `${result.positive_label} Risk`;

    // Probability bars
    const negProb = result.negative_prob;
    const posProb = result.positive_prob;

    document.getElementById('negative-prob-val').textContent = negProb.toFixed(1) + '%';
    document.getElementById('positive-prob-val').textContent  = posProb.toFixed(1) + '%';

    setTimeout(() => {
        document.getElementById('negative-bar').style.width = negProb + '%';
        document.getElementById('positive-bar').style.width  = posProb + '%';
    }, 50);

    // Circular gauge — confidence
    const conf = result.confidence;
    document.getElementById('confidence-val').textContent = conf.toFixed(1) + '%';
    const deg  = (conf / 100) * 360;
    const circle = document.getElementById('progress-circle');
    const accent  = getComputedStyle(document.body).getPropertyValue('--accent').trim();
    circle.style.background =
        `conic-gradient(${accent} ${deg}deg, var(--bg-input) ${deg}deg)`;

    // Model tiles
    const modelMap = {
        'SVM':                 ['svm',  '#svm-diag',  '#svm-prob',  '#tile-svm'],
        'Logistic Regression': ['lr',   '#lr-diag',   '#lr-prob',   '#tile-lr'],
        'Random Forest':       ['rf',   '#rf-diag',   '#rf-prob',   '#tile-rf'],
        'XGBoost':             ['xgb',  '#xgb-diag',  '#xgb-prob',  '#tile-xgb'],
    };

    let votes = { positive: 0, negative: 0 };

    Object.entries(result.models).forEach(([name, mRes]) => {
        const [, diagId, probId, tileId] = modelMap[name] || [];
        if (!diagId) return;

        const isPos = mRes.diagnosis === result.positive_label;
        if (isPos) votes.positive++; else votes.negative++;

        const diagEl = document.querySelector(diagId);
        const probEl = document.querySelector(probId);
        const tileEl = document.querySelector(tileId);

        if (diagEl) {
            diagEl.textContent = mRes.diagnosis;
            diagEl.style.color = isPos ? '#ff4d6d' : 'var(--accent)';
        }
        if (probEl) {
            probEl.textContent = `${mRes.positive_prob.toFixed(1)}% ${result.positive_label} Risk`;
        }
        if (tileEl) {
            tileEl.className = `model-tile ${isPos ? 'positive' : 'negative'} fade-in`;
        }
    });

    // Consensus subtitle
    const total = votes.positive + votes.negative;
    document.getElementById('consensus-subtitle').textContent =
        `${votes.positive}/${total} algorithms: ${result.positive_label}`;
}

function resetResults() {
    const placeholder = document.getElementById('result-placeholder');
    const content     = document.getElementById('result-content');
    if (placeholder) placeholder.style.display = 'block';
    if (content)     content.style.display     = 'none';

    // Reset tiles
    ['tile-svm','tile-lr','tile-rf','tile-xgb'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.className = 'model-tile';
    });
    ['svm-diag','lr-diag','rf-diag','xgb-diag'].forEach(id => {
        const el = document.getElementById(id);
        if (el) { el.textContent = '--'; el.style.color = ''; }
    });
    ['svm-prob','lr-prob','rf-prob','xgb-prob'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.textContent = '--% Risk';
    });

    document.getElementById('consensus-subtitle').textContent = 'Awaiting input';
}

// ── Model Accuracy Tags ─────────────────────────────────────────────────────
function updateModelTags(benchmarks) {
    if (!benchmarks) return;

    const tagMap = {
        'SVM':                 'svm-acc-tag',
        'Logistic Regression': 'lr-acc-tag',
        'Random Forest':       'rf-acc-tag',
        'XGBoost':             'xgb-acc-tag',
    };

    // Find best accuracy
    let bestAcc  = 0;
    let bestName = '';
    Object.entries(benchmarks).forEach(([name, m]) => {
        if (m.accuracy > bestAcc) { bestAcc = m.accuracy; bestName = name; }
    });

    Object.entries(tagMap).forEach(([name, tagId]) => {
        const el = document.getElementById(tagId);
        if (!el) return;
        const m = benchmarks[name];
        if (!m) { el.textContent = '--'; return; }

        if (name === bestName) {
            el.textContent = `Best (${(m.accuracy * 100).toFixed(2)}%)`;
            el.className   = 'tag tag-primary';
        } else {
            el.textContent = `${(m.accuracy * 100).toFixed(2)}% Acc`;
            el.className   = 'tag';
        }
    });
}

// ── Benchmark Chart ──────────────────────────────────────────────────────────
function renderBenchmarkChart(benchmarks, theme) {
    const ctx = document.getElementById('benchmarkChart');
    if (!ctx || !benchmarks) return;

    if (benchmarkChart) {
        benchmarkChart.destroy();
        benchmarkChart = null;
    }

    const themeColors = THEME_ACCENTS[theme] || THEME_ACCENTS.teal;
    const accent = themeColors.accent;

    const modelNames  = Object.keys(benchmarks);
    const metrics     = ['accuracy', 'precision', 'recall', 'f1', 'auc'];
    const metricLabels= ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'];

    // Build datasets: one bar group per model
    const palette = [
        accent,
        'rgba(99,179,237,0.85)',
        'rgba(246,173,85,0.85)',
        'rgba(154,230,180,0.85)'
    ];

    const datasets = modelNames.map((name, i) => ({
        label:           name,
        data:            metrics.map(m => +(benchmarks[name][m] * 100).toFixed(2)),
        backgroundColor: palette[i] || palette[0],
        borderRadius:    5,
        borderSkipped:   false,
    }));

    benchmarkChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels:   metricLabels,
            datasets: datasets,
        },
        options: {
            responsive:          true,
            maintainAspectRatio: false,
            animation:           { duration: 600, easing: 'easeOutQuart' },
            plugins: {
                legend: {
                    labels: {
                        color:    '#8ba3c7',
                        font:     { family: 'Outfit', size: 11 },
                        boxWidth: 12,
                        padding:  12,
                    }
                },
                tooltip: {
                    backgroundColor: '#0f1a2e',
                    borderColor:     'rgba(99,140,210,0.3)',
                    borderWidth:     1,
                    titleColor:      '#e8eef8',
                    bodyColor:       '#8ba3c7',
                    padding:         10,
                    callbacks: {
                        label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(2)}%`
                    }
                }
            },
            scales: {
                x: {
                    ticks:  { color: '#8ba3c7', font: { family: 'Outfit', size: 11 } },
                    grid:   { color: 'rgba(99,140,210,0.08)' },
                },
                y: {
                    min:    60,
                    max:    100,
                    ticks:  { color: '#8ba3c7', font: { family: 'Outfit', size: 11 },
                              callback: v => v + '%' },
                    grid:   { color: 'rgba(99,140,210,0.08)' },
                }
            }
        }
    });
}

// ── Utilities ────────────────────────────────────────────────────────────────
function sanitizeId(name) {
    return name.replace(/[^a-zA-Z0-9]/g, '_');
}

function formatFeatureName(name) {
    // Snake-case → Title Case with special abbreviation expansion
    const expansions = {
        cp: 'Chest Pain Type', trestbps: 'Resting BP', chol: 'Cholesterol',
        fbs: 'Fasting Blood Sugar', restecg: 'Rest ECG', thalach: 'Max Heart Rate',
        exang: 'Exercise Angina', oldpeak: 'ST Depression', slope: 'Slope',
        ca: 'Major Vessels', thal: 'Thalassemia', sex: 'Sex',
        age: 'Age', target: 'Target',
        BMI: 'BMI', DiabetesPedigreeFunction: 'Diabetes Pedigree',
    };
    if (expansions[name]) return expansions[name];
    return name
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase())
        .replace(/\bSe\b/, 'SE')
        .replace(/\bBmi\b/, 'BMI');
}
