// ============================================================
// SAFEFLAME LIVE MONITORING
// ============================================================

let monitoringStarted = false;


// ============================================================
// START MONITORING
// ============================================================

async function startMonitoring() {

    if (monitoringStarted) {
        return;
    }

    try {

        const response = await fetch(
            "/api/start",
            {
                method: "POST"
            }
        );

        const result =
            await response.json();

        console.log(
            "Monitoring:",
            result.message
        );

        monitoringStarted = true;

    }

    catch (error) {

        console.error(
            "Start monitoring error:",
            error
        );

    }
}


// ============================================================
// UPDATE LIVE DATA
// ============================================================

async function updateLiveData() {

    try {

        const response =
            await fetch(
                "/api/sensor"
            );

        const data =
            await response.json();


        // ====================================================
        // VOLTAGE
        // ====================================================

        const voltageElement =
            document.getElementById(
                "voltageValue"
            );

        if (voltageElement) {

            voltageElement.textContent =
                Number(
                    data.voltage
                ).toFixed(2);

        }


        // ====================================================
        // CURRENT
        // ====================================================

        const currentElement =
            document.getElementById(
                "currentValue"
            );

        if (currentElement) {

            currentElement.textContent =
                Number(
                    data.current
                ).toFixed(2);

        }


        // ====================================================
        // TEMPERATURE
        // ====================================================

        const temperatureElement =
            document.getElementById(
                "temperatureValue"
            );

        if (temperatureElement) {

            temperatureElement.textContent =
                Number(
                    data.temperature
                ).toFixed(2);

        }


        // ====================================================
        // GAS
        // ====================================================

        const gasElement =
            document.getElementById(
                "gasValue"
            );

        if (gasElement) {

            gasElement.textContent =
                Number(
                    data.gas
                ).toFixed(2);

        }


        // ====================================================
        // PREDICTION
        // ====================================================

        const predictionElement =
            document.getElementById(
                "prediction"
            );

        if (predictionElement) {

            predictionElement.textContent =
                data.prediction;

        }


        // ====================================================
        // CONFIDENCE
        // ====================================================

        const confidenceElement =
            document.getElementById(
                "confidence"
            );

        if (confidenceElement) {

            confidenceElement.textContent =
                Number(
                    data.confidence
                ).toFixed(2)
                + "%";

        }


        // ====================================================
        // CONNECTION STATUS
        // ====================================================

        const connection =
            document.getElementById(
                "connectionStatus"
            );

        if (connection) {

            if (data.connected) {

                connection.textContent =
                    "ESP32: CONNECTED";

                connection.style.color =
                    "#22c55e";

            }

            else {

                connection.textContent =
                    "ESP32: DISCONNECTED";

                connection.style.color =
                    "#ef4444";

            }

        }


        // ====================================================
        // UPDATE PREDICTION COLOR
        // ====================================================

        updatePredictionColor(
            data.prediction
        );


        // ====================================================
        // UPDATE CHARTS
        // ====================================================

        if (
            typeof updateCharts ===
            "function"
        ) {

            updateCharts(data);

        }

    }

    catch (error) {

        console.log(
            "Live data error:",
            error
        );

    }

}


// ============================================================
// PREDICTION COLOR
// ============================================================

function updatePredictionColor(
    prediction
) {

    const element =
        document.getElementById(
            "prediction"
        );

    const dot =
        document.getElementById(
            "statusDot"
        );

    if (!element) {
        return;
    }

    const value =
        String(
            prediction
        ).toUpperCase();


    if (
        value.includes("FIRE")
    ) {

        element.style.color =
            "#ef4444";

        if (dot) {

            dot.style.background =
                "#ef4444";

        }

    }

    else if (
        value.includes("WARNING")
    ) {

        element.style.color =
            "#f59e0b";

        if (dot) {

            dot.style.background =
                "#f59e0b";

        }

    }

    else if (
        value.includes("NORMAL")
    ) {

        element.style.color =
            "#22c55e";

        if (dot) {

            dot.style.background =
                "#22c55e";

        }

    }

    else {

        element.style.color =
            "#94a3b8";

        if (dot) {

            dot.style.background =
                "#64748b";

        }

    }

}


// ============================================================
// START
// ============================================================

startMonitoring();

updateLiveData();


// ============================================================
// UPDATE EVERY SECOND
// ============================================================

setInterval(
    updateLiveData,
    1000
);