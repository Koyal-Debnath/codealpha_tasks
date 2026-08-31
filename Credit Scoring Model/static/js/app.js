/* ==========================================================================
   Credit Scoring Intelligence System - JavaScript Frontend Logic
   ========================================================================== */

document.addEventListener('DOMContentLoaded', () => {
    updateFormPreviews();
    loadModelMetrics();
});

async function loadModelMetrics() {
    try {
        const response = await fetch('/api/metrics');
        const metrics = await response.json();

        document.getElementById('metric-accuracy').innerText = `${(metrics.accuracy * 100).toFixed(2)}%`;
        document.getElementById('metric-roc-auc').innerText = metrics.roc_auc.toFixed(3);
        document.getElementById('metric-f1').innerText = metrics.f1_score.toFixed(3);
        document.getElementById('metric-records').innerText = `${metrics.dataset_records} Profiles`;

        const accuracyBadge = document.querySelector('.accuracy-badge');
        if (accuracyBadge) {
            accuracyBadge.innerHTML = `<i class="fa-solid fa-bolt"></i> ${(metrics.accuracy * 100).toFixed(2)}% Accuracy`;
        }

        const chart = document.getElementById('model-comparison-chart');
        if (chart && metrics.chart_path) {
            chart.src = `/static/${metrics.chart_path}?v=${Date.now()}`;
        }

        const chartMap = {
            'confusion-matrix-chart': metrics.chart_paths?.confusion_matrix,
            'feature-importance-chart': metrics.chart_paths?.feature_importance,
            'roc-curve-chart': metrics.chart_paths?.roc_curve
        };

        Object.entries(chartMap).forEach(([elementId, chartPath]) => {
            const chartElement = document.getElementById(elementId);
            if (chartElement && chartPath) {
                chartElement.src = `/static/${chartPath}?v=${Date.now()}`;
            }
        });
    } catch (err) {
        console.warn('Unable to load model metrics.', err);
    }
}

// Tab Switcher
function switchTab(tabName) {
    const btnAssessment = document.getElementById('tab-assessment');
    const btnAnalytics = document.getElementById('tab-analytics');
    const secAssessment = document.getElementById('section-assessment');
    const secAnalytics = document.getElementById('section-analytics');

    if (tabName === 'assessment') {
        btnAssessment.classList.add('active');
        btnAnalytics.classList.remove('active');
        secAssessment.classList.remove('hidden');
        secAnalytics.classList.add('hidden');
    } else {
        btnAnalytics.classList.add('active');
        btnAssessment.classList.remove('active');
        secAnalytics.classList.remove('hidden');
        secAssessment.classList.add('hidden');
    }
}

// Live Form Preview Calculator
function updateFormPreviews() {
    const age = parseInt(document.getElementById('age').value);
    const income = parseFloat(document.getElementById('income').value);
    const maritalStatus = document.getElementById('marital_status').value;
    const children = parseInt(document.getElementById('children').value);

    // Update Slider Value Labels
    document.getElementById('age-val').innerText = age;
    document.getElementById('income-val').innerText = '$' + income.toLocaleString('en-US');
    document.getElementById('children-val').innerText = children;

    // Feature Engineering Calculations
    const adults = maritalStatus === 'Married' ? 2 : 1;
    const householdSize = adults + children;
    const perCapitaIncome = Math.round(income / householdSize);

    document.getElementById('preview-household-size').innerText = `${householdSize} member${householdSize > 1 ? 's' : ''}`;
    document.getElementById('preview-per-capita').innerText = `$${perCapitaIncome.toLocaleString('en-US')} / yr`;
}

// Async API Prediction Call
async function runPrediction() {
    const btn = document.getElementById('predict-btn');
    const originalBtnHtml = btn.innerHTML;

    // Show loading state
    btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Calculating Model Inference...';
    btn.disabled = true;

    const payload = {
        age: parseInt(document.getElementById('age').value),
        gender: document.getElementById('gender').value,
        income: parseFloat(document.getElementById('income').value),
        education: document.getElementById('education').value,
        marital_status: document.getElementById('marital_status').value,
        children: parseInt(document.getElementById('children').value),
        home_ownership: document.getElementById('home_ownership').value
    };

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (data.status === 'success') {
            displayResults(data);
        } else {
            alert('Prediction Error: ' + (data.message || 'Unknown error occurred.'));
        }
    } catch (err) {
        console.error(err);
        alert('Failed to connect to backend server. Make sure app.py is running.');
    } finally {
        btn.innerHTML = originalBtnHtml;
        btn.disabled = false;
    }
}

// Display Results in Dashboard
function displayResults(data) {
    const placeholder = document.getElementById('results-placeholder');
    const content = document.getElementById('results-content');

    placeholder.classList.add('hidden');
    content.classList.remove('hidden');

    const score = data.predicted_score; // "High", "Average", "Low"
    const scoreBadge = document.getElementById('score-badge');
    const scoreLabel = document.getElementById('score-label');
    const scoreSubtext = document.getElementById('score-subtext');

    // Reset badge classes
    scoreBadge.className = 'score-badge';

    if (score === 'High') {
        scoreBadge.classList.add('badge-high');
        scoreLabel.innerText = 'HIGH CREDIT';
        scoreSubtext.innerText = 'Prime Applicant • Low Default Risk';
    } else if (score === 'Average') {
        scoreBadge.classList.add('badge-avg');
        scoreLabel.innerText = 'AVERAGE CREDIT';
        scoreSubtext.innerText = 'Moderate Risk Profile • Standard Terms';
    } else {
        scoreBadge.classList.add('badge-low');
        scoreLabel.innerText = 'LOW CREDIT';
        scoreSubtext.innerText = 'Subprime Rating • Elevated Credit Risk';
    }

    // Probability Bars
    const probs = data.probabilities;
    const probHigh = Math.round((probs['High'] || 0) * 100);
    const probAvg = Math.round((probs['Average'] || 0) * 100);
    const probLow = Math.round((probs['Low'] || 0) * 100);

    document.getElementById('prob-high-val').innerText = `${probHigh}%`;
    document.getElementById('bar-high').style.width = `${probHigh}%`;

    document.getElementById('prob-avg-val').innerText = `${probAvg}%`;
    document.getElementById('bar-avg').style.width = `${probAvg}%`;

    document.getElementById('prob-low-val').innerText = `${probLow}%`;
    document.getElementById('bar-low').style.width = `${probLow}%`;

    // Insights List
    const insightsList = document.getElementById('insights-list');
    insightsList.innerHTML = '';

    data.insights.forEach(item => {
        const li = document.createElement('li');
        li.className = item.type;
        
        let iconClass = 'fa-circle-info';
        if (item.type === 'positive') iconClass = 'fa-circle-check';
        if (item.type === 'risk') iconClass = 'fa-triangle-exclamation';

        li.innerHTML = `<i class="fa-solid ${iconClass}"></i> ${item.text}`;
        insightsList.appendChild(li);
    });
}
