// ============================================================
// SAFEFLAME AI
// ACCURACY PAGE
// ============================================================

document.addEventListener("DOMContentLoaded", function () {

    loadMetrics();

});


// ============================================================
// LOAD METRICS
// ============================================================

async function loadMetrics() {

    try {

        const response = await fetch("/api/metrics");

        if (!response.ok) {
            throw new Error("Failed to load metrics");
        }

        const metrics = await response.json();

        console.log("METRICS:", metrics);


        // ----------------------------------------------------
        // Metric cards
        // ----------------------------------------------------

        document.getElementById("accuracy").textContent =
            (Number(metrics.accuracy) * 100).toFixed(2) + "%";

        document.getElementById("precision").textContent =
            (Number(metrics.precision) * 100).toFixed(2) + "%";

        document.getElementById("recall").textContent =
            (Number(metrics.recall) * 100).toFixed(2) + "%";

        document.getElementById("f1").textContent =
            (Number(metrics.f1_score) * 100).toFixed(2) + "%";


        // ----------------------------------------------------
        // Training charts
        // ----------------------------------------------------

        createAccuracyChart(metrics);

        createLossChart(metrics);

    }

    catch (error) {

        console.error(
            "Accuracy page error:",
            error
        );

        document.getElementById("accuracy").textContent = "Error";
        document.getElementById("precision").textContent = "Error";
        document.getElementById("recall").textContent = "Error";
        document.getElementById("f1").textContent = "Error";

    }

}


// ============================================================
// ACCURACY CHART
// ============================================================

function createAccuracyChart(metrics) {

    const canvas =
        document.getElementById("accuracyChart");

    if (!canvas) {
        console.error("accuracyChart not found");
        return;
    }


    const ctx = canvas.getContext("2d");


    const training =
        metrics.training_accuracy.map(
            value => Number(value) * 100
        );

    const validation =
        metrics.validation_accuracy.map(
            value => Number(value) * 100
        );


    const labels =
        training.map(
            (_, index) => "Epoch " + (index + 1)
        );


    new Chart(ctx, {

        type: "line",

        data: {

            labels: labels,

            datasets: [

                {
                    label: "Training Accuracy",

                    data: training,

                    borderWidth: 2,

                    tension: 0.3,

                    fill: false
                },

                {
                    label: "Validation Accuracy",

                    data: validation,

                    borderWidth: 2,

                    tension: 0.3,

                    fill: false
                }

            ]

        },

        options: {

            responsive: true,

            maintainAspectRatio: false,

            scales: {

                y: {

                    beginAtZero: false,

                    min: 0,

                    max: 100,

                    ticks: {

                        callback: function(value) {

                            return value + "%";

                        }

                    }

                }

            },

            plugins: {

                legend: {

                    display: true

                }

            }

        }

    });

}


// ============================================================
// LOSS CHART
// ============================================================

function createLossChart(metrics) {

    const canvas =
        document.getElementById("lossChart");

    if (!canvas) {
        console.error("lossChart not found");
        return;
    }


    const ctx = canvas.getContext("2d");


    const training =
        metrics.training_loss.map(
            value => Number(value)
        );

    const validation =
        metrics.validation_loss.map(
            value => Number(value)
        );


    const labels =
        training.map(
            (_, index) => "Epoch " + (index + 1)
        );


    new Chart(ctx, {

        type: "line",

        data: {

            labels: labels,

            datasets: [

                {
                    label: "Training Loss",

                    data: training,

                    borderWidth: 2,

                    tension: 0.3,

                    fill: false
                },

                {
                    label: "Validation Loss",

                    data: validation,

                    borderWidth: 2,

                    tension: 0.3,

                    fill: false
                }

            ]

        },

        options: {

            responsive: true,

            maintainAspectRatio: false,

            plugins: {

                legend: {

                    display: true

                }

            }

        }

    });

}