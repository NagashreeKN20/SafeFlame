
// ============================================================
// SAFEFLAME LIVE CHARTS - CORRECTED VERSION
// ============================================================

const MAX_DATA_POINTS = 20;

const labels = [];

const voltageData = [];
const currentData = [];
const temperatureData = [];
const gasData = [];

let voltageChart = null;
let currentChart = null;
let temperatureChart = null;
let gasChart = null;


// ============================================================
// CREATE CHART
// ============================================================

function createChart(canvasId, label, dataArray, color) {

    const canvas = document.getElementById(canvasId);

    if (!canvas) {
        console.error("Canvas not found:", canvasId);
        return null;
    }

    if (typeof Chart === "undefined") {
        console.error("Chart.js is not loaded!");
        return null;
    }

    return new Chart(canvas, {

        type: "line",

        data: {
            labels: labels,

            datasets: [{
                label: label,
                data: dataArray,
                borderColor: color,
                backgroundColor: color,
                borderWidth: 2,
                tension: 0.3,
                fill: false,
                pointRadius: 2,
                pointHoverRadius: 5
            }]
        },

        options: {

            responsive: true,
            maintainAspectRatio: false,
            animation: false,

            interaction: {
                intersect: false,
                mode: "index"
            },

            plugins: {
                legend: {
                    display: true
                }
            },

            scales: {

                x: {
                    title: {
                        display: true,
                        text: "Time"
                    }
                },

                y: {
                    beginAtZero: false
                }

            }

        }

    });

}


// ============================================================
// INITIALIZE ALL FOUR CHARTS
// ============================================================

function initializeCharts() {

    if (typeof Chart === "undefined") {
        console.error("Chart.js failed to load.");
        return;
    }

    if (voltageChart) return;

    voltageChart = createChart(
        "voltageChart",
        "Voltage (V)",
        voltageData,
        "#f59e0b"
    );

    currentChart = createChart(
        "currentChart",
        "Current (A)",
        currentData,
        "#3b82f6"
    );

    temperatureChart = createChart(
        "temperatureChart",
        "Temperature (°C)",
        temperatureData,
        "#ef4444"
    );

    gasChart = createChart(
        "gasChart",
        "Gas Level (ADC)",
        gasData,
        "#22c55e"
    );

}


// ============================================================
// UPDATE LIVE CHARTS
// ============================================================

function updateCharts(data) {

    if (!data || data.connected !== true) {
        return;
    }

    if (!voltageChart) {
        initializeCharts();
    }

    if (!voltageChart) {
        return;
    }

    const values = [
        Number(data.voltage),
        Number(data.current),
        Number(data.temperature),
        Number(data.gas)
    ];

    if (!values.every(Number.isFinite)) {
        console.warn("Invalid sensor data:", data);
        return;
    }

    const now = new Date().toLocaleTimeString();

    labels.push(now);

    voltageData.push(values[0]);
    currentData.push(values[1]);
    temperatureData.push(values[2]);
    gasData.push(values[3]);

    if (labels.length > MAX_DATA_POINTS) {

        labels.shift();

        voltageData.shift();
        currentData.shift();
        temperatureData.shift();
        gasData.shift();

    }

    voltageChart.update("none");
    currentChart.update("none");
    temperatureChart.update("none");
    gasChart.update("none");

}


// ============================================================
// INITIALIZE WHEN PAGE LOADS
// ============================================================

document.addEventListener("DOMContentLoaded", function () {
    initializeCharts();
});
