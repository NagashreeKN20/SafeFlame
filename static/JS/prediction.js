// ============================================================
// SAFEFLAME PREDICTION
// ============================================================


async function updatePrediction() {

    try {

        const response =
            await fetch(
                "/api/sensor"
            );

        const data =
            await response.json();


        const prediction =
            document.getElementById(
                "prediction"
            );


        const confidence =
            document.getElementById(
                "confidence"
            );


        const reason =
            document.getElementById(
                "reason"
            );


        prediction.textContent =
            data.prediction;


        confidence.textContent =
            Number(
                data.confidence
            ).toFixed(2)
            + "%";


        reason.textContent =
            data.reason;


        const value =
            data.prediction.toUpperCase();


        if (
            value.includes("FIRE")
        ) {

            prediction.style.color =
                "#ef4444";

        }

        else if (
            value.includes("WARNING")
        ) {

            prediction.style.color =
                "#f59e0b";

        }

        else if (
            value.includes("NORMAL")
        ) {

            prediction.style.color =
                "#22c55e";

        }

        else {

            prediction.style.color =
                "#94a3b8";

        }

    }

    catch (error) {

        console.log(error);

    }

}


updatePrediction();


setInterval(
    updatePrediction,
    1000
);