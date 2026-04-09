const API_URL = 'http://localhost:8000/api';

// UI Elements
const btnInit = document.getElementById('btn-init');
const btnTrain = document.getElementById('btn-train');
const btnTrainAuto = document.getElementById('btn-train-auto');
const btnSample = document.getElementById('btn-sample');
const btnPredict = document.getElementById('btn-predict');

const statusMessage = document.getElementById('status-message');
const valVersion = document.getElementById('val-version');
const valAccuracy = document.getElementById('val-accuracy');
const trainingGroup = document.getElementById('training-group');

const inputFeatures = document.getElementById('input-features');
const trueLabelDisplay = document.getElementById('true-label-display');
const predClass = document.getElementById('pred-class');
const predProb = document.getElementById('pred-prob');
const predVersion = document.getElementById('pred-version');
const resultBox = document.getElementById('result-box');

// Chart Setup
const ctx = document.getElementById('accuracyChart').getContext('2d');
const accuracyChart = new Chart(ctx, {
    type: 'line',
    data: {
        labels: [],
        datasets: [{
            label: 'Global Model Accuracy (%)',
            data: [],
            borderColor: '#3b82f6',
            backgroundColor: 'rgba(59, 130, 246, 0.2)',
            borderWidth: 2,
            tension: 0.3,
            fill: true
        }]
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
            y: {
                beginAtZero: true,
                max: 100,
                grid: { color: 'rgba(255,255,255,0.05)' },
                ticks: { color: '#94a3b8' }
            },
            x: {
                grid: { color: 'rgba(255,255,255,0.05)' },
                ticks: { color: '#94a3b8' }
            }
        },
        plugins: {
            legend: { labels: { color: '#e0e6ed' } }
        }
    }
});

function updateChart(history) {
    accuracyChart.data.labels = history.map(h => `v${h.version}`);
    accuracyChart.data.datasets[0].data = history.map(h => (h.accuracy * 100).toFixed(2));
    accuracyChart.update();
}

// Initializing
btnInit.addEventListener('click', async () => {
    const clients = parseInt(document.getElementById('num-clients').value);
    const samples = parseInt(document.getElementById('num-samples').value);
    
    btnInit.disabled = true;
    btnInit.textContent = "Initializing...";
    
    try {
        const response = await fetch(`${API_URL}/initialize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ num_clients: clients, num_samples: samples })
        });
        
        const data = await response.json();
        
        statusMessage.textContent = `Success: ${data.message} Initial accuracy: ${(data.initial_accuracy * 100).toFixed(2)}%`;
        statusMessage.style.color = '#10b981';
        
        valVersion.textContent = `v0`;
        valAccuracy.textContent = `${(data.initial_accuracy * 100).toFixed(2)}%`;
        
        updateChart(data.history);
        
        // Enable further actions
        trainingGroup.classList.remove('disabled');
        btnSample.classList.remove('disabled');
        
    } catch (e) {
        statusMessage.textContent = `Error connecting to backend: ${e.message}`;
        statusMessage.style.color = '#ef4444';
    } finally {
        btnInit.textContent = "Initialize System";
        btnInit.disabled = false;
    }
});

// Train Round
async function runRound() {
    statusMessage.textContent = "Running federated training round...";
    statusMessage.style.color = '#3b82f6';
    
    btnTrain.disabled = true;
    btnTrainAuto.disabled = true;
    
    try {
        const response = await fetch(`${API_URL}/train_round`, { method: 'POST' });
        const data = await response.json();
        
        valVersion.textContent = `v${data.version}`;
        valAccuracy.textContent = `${(data.accuracy * 100).toFixed(2)}%`;
        statusMessage.textContent = `Round complete! Model updated to v${data.version}.`;
        statusMessage.style.color = '#10b981';
        
        updateChart(data.history);
        
    } catch (e) {
        statusMessage.textContent = `Training failed: ${e.message}`;
        statusMessage.style.color = '#ef4444';
    } finally {
        btnTrain.disabled = false;
        btnTrainAuto.disabled = false;
    }
}

btnTrain.addEventListener('click', runRound);

btnTrainAuto.addEventListener('click', async () => {
    for (let i = 0; i < 5; i++) {
        await runRound();
        await new Promise(r => setTimeout(r, 600)); // Sleep slight
    }
});

// Inference
let currentSample = null;

btnSample.addEventListener('click', async () => {
    try {
        const res = await fetch(`${API_URL}/sample`);
        const data = await res.json();
        
        currentSample = data.features;
        inputFeatures.value = JSON.stringify(currentSample, null, 2);
        trueLabelDisplay.textContent = `True Class: ${data.true_label}`;
        
        // Reset prediction UI
        predClass.textContent = '?';
        predProb.textContent = 'Probability: -';
        predVersion.textContent = 'Model Version: -';
        resultBox.style.background = 'radial-gradient(circle at center, rgba(16,185,129,0.1) 0%, var(--bg-secondary) 100%)';
        
        btnPredict.classList.remove('disabled');
    } catch (e) {
        alert("Make sure system is initialized first!");
    }
});

btnPredict.addEventListener('click', async () => {
    if (!currentSample) return;
    
    btnPredict.textContent = "Predicting...";
    try {
        const res = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ features: currentSample })
        });
        const data = await res.json();
        
        predClass.textContent = `Class ${data.prediction}`;
        predProb.textContent = `Probability: ${(data.probability * 100).toFixed(1)}%`;
        predVersion.textContent = `Model Version: v${data.version_used}`;
        
        if (data.prediction === 1) {
            resultBox.style.background = 'radial-gradient(circle at center, rgba(139, 92, 246, 0.2) 0%, var(--bg-secondary) 100%)';
            predClass.style.color = '#8b5cf6';
        } else {
            resultBox.style.background = 'radial-gradient(circle at center, rgba(59, 130, 246, 0.2) 0%, var(--bg-secondary) 100%)';
            predClass.style.color = '#3b82f6';
        }
    } catch (e) {
        alert("Prediction failed: " + e.message);
    } finally {
        btnPredict.textContent = "Predict with Global Model";
    }
});
