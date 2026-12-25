import os
import re
import json
import csv
import time
import threading
from datetime import datetime

import numpy as np
import joblib
import tensorflow as tf

from flask import Flask, render_template, jsonify, send_file


# ============================================================
# SAFEFLAME AI - COMPLETE APP.PY
# ============================================================

app = Flask(__name__)


# ============================================================
# SETTINGS
# ============================================================

MODEL_FILE = "fire_prediction_lstm.keras"
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "label_encoder.pkl"
METRICS_FILE = "metrics.json"

TIME_STEPS = 10

SERIAL_PORT = "COM3"
BAUD_RATE = 115200

# ============================================================
# REAL-TIME SENSOR DATA STORAGE (CSV)
# ============================================================

LIVE_DATA_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "safeflame_live_data.csv"
)


# ============================================================
# STARTUP STABILIZATION
# ============================================================
# During the first 20 seconds after ESP32 connection:
#
# - Dashboard = NORMAL
# - Green LED = ON
# - Red LED = OFF
# - Buzzer = OFF
#
# Sensor values are collected during this period.
# After 20 seconds, LSTM prediction starts.
# ============================================================

STARTUP_STABILIZATION_SECONDS = 20

startup_time = None
startup_complete = False


# ============================================================
# DEMO MODE
# ============================================================

demo_mode = False

demo_voltage_offset = 0.0
demo_current_offset = 0.0
demo_temperature_offset = 0.0
demo_gas_offset = 0.0


# ============================================================
# DEMO STEP VALUES
# ============================================================

DEMO_VOLTAGE_STEP = 50.0
DEMO_CURRENT_STEP = 1.0
DEMO_TEMPERATURE_STEP = 15.0
DEMO_GAS_STEP = 100.0


# ============================================================
# MAXIMUM DEMO LIMITS
# ============================================================

MAX_VOLTAGE = 1000.0
MAX_CURRENT = 30.0
MAX_TEMPERATURE = 150.0
MAX_GAS = 4095.0


# ============================================================
# GLOBAL VARIABLES
# ============================================================

monitoring = False

serial_connection = None
serial_thread = None

lstm_sequence = []

data_lock = threading.Lock()


# ============================================================
# REAL-TIME CSV STORAGE FUNCTIONS
# ============================================================

def initialize_live_csv():

    try:

        if not os.path.exists(LIVE_DATA_FILE):

            with open(
                LIVE_DATA_FILE,
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    "timestamp",
                    "voltage",
                    "current",
                    "temperature",
                    "gas",
                    "prediction",
                    "confidence",
                    "demo_mode"
                ])

            print(f"Live data CSV created: {LIVE_DATA_FILE}")

        else:

            print(f"Live data CSV found: {LIVE_DATA_FILE}")

    except Exception as e:

        print("CSV INITIALIZATION ERROR:", e)


def save_live_data(
    voltage,
    current,
    temperature,
    gas,
    prediction=None,
    confidence=None,
    is_demo=False
):

    try:

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(
            LIVE_DATA_FILE,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                timestamp,
                round(float(voltage), 2),
                round(float(current), 2),
                round(float(temperature), 2),
                round(float(gas), 2),
                prediction,
                round(float(confidence), 2) if confidence is not None else None,
                bool(is_demo)
            ])

    except Exception as e:

        print("LIVE DATA SAVE ERROR:", e)


# ============================================================
# SENSOR DATA
# ============================================================

sensor_data = {

    "voltage": 0.0,
    "current": 0.0,
    "temperature": 0.0,
    "gas": 0.0,

    "prediction": "WAITING",
    "confidence": 0.0,

    "reason": "Waiting for sensor data",

    "led": "OFF",
    "buzzer": "OFF",

    "connected": False,
    "monitoring": False,

    "timestamp": "--",

    "demo_mode": False,

    "stabilizing": True,
    "stabilization_remaining": STARTUP_STABILIZATION_SECONDS
}


# ============================================================
# LOAD MACHINE LEARNING FILES
# ============================================================

print()
print("========================================")
print("        SAFEFLAME AI STARTING")
print("========================================")
print()

print("Loading LSTM model...")

try:

    model = tf.keras.models.load_model(
        MODEL_FILE
    )

    scaler = joblib.load(
        SCALER_FILE
    )

    encoder = joblib.load(
        ENCODER_FILE
    )

    print("Model loaded successfully.")

except Exception as e:

    print()
    print("MODEL LOADING ERROR:")
    print(e)
    print()

    raise


# ============================================================
# IMPORT SERIAL
# ============================================================

try:

    import serial

    print("PySerial loaded successfully.")

except ImportError:

    serial = None

    print()
    print("ERROR: pyserial is not installed.")
    print("Run:")
    print("pip install pyserial")
    print()


# ============================================================
# APPLY DEMO VALUES
# ============================================================

def apply_demo_values(
    voltage,
    current,
    temperature,
    gas
):

    global demo_mode

    global demo_voltage_offset
    global demo_current_offset
    global demo_temperature_offset
    global demo_gas_offset

    # --------------------------------------------------------
    # Demo OFF
    # --------------------------------------------------------

    if not demo_mode:

        return (
            voltage,
            current,
            temperature,
            gas
        )

    # --------------------------------------------------------
    # Apply demo offsets
    # --------------------------------------------------------

    voltage += demo_voltage_offset

    current += demo_current_offset

    temperature += demo_temperature_offset

    gas += demo_gas_offset

    # --------------------------------------------------------
    # Keep within limits
    # --------------------------------------------------------

    voltage = max(
        0.0,
        min(
            voltage,
            MAX_VOLTAGE
        )
    )

    current = max(
        0.0,
        min(
            current,
            MAX_CURRENT
        )
    )

    temperature = max(
        0.0,
        min(
            temperature,
            MAX_TEMPERATURE
        )
    )

    gas = max(
        0.0,
        min(
            gas,
            MAX_GAS
        )
    )

    return (
        voltage,
        current,
        temperature,
        gas
    )


# ============================================================
# SEND COMMAND TO ESP32
# ============================================================

def send_esp32_command(command):

    global serial_connection

    if serial_connection is None:
        return

    try:

        serial_connection.write(
            (command + "\n").encode()
        )

        serial_connection.flush()

        print(
            "FLASK -> ESP32:",
            command
        )

    except Exception as e:

        print(
            "COMMAND SEND ERROR:",
            e
        )


# ============================================================
# MAKE LSTM PREDICTION
# ============================================================

def make_prediction(
    voltage,
    current,
    temperature,
    gas
):

    global lstm_sequence

    sample = [

        float(voltage),
        float(current),
        float(temperature),
        float(gas)

    ]

    # --------------------------------------------------------
    # Add reading
    # --------------------------------------------------------

    lstm_sequence.append(sample)

    # --------------------------------------------------------
    # Keep last TIME_STEPS
    # --------------------------------------------------------

    if len(lstm_sequence) > TIME_STEPS:

        lstm_sequence = (
            lstm_sequence[-TIME_STEPS:]
        )

    # --------------------------------------------------------
    # Wait until sequence complete
    # --------------------------------------------------------

    if len(lstm_sequence) < TIME_STEPS:

        return (

            "WAITING",

            0.0,

            "Collecting sensor data "
            f"({len(lstm_sequence)}/{TIME_STEPS})"

        )

    try:

        sequence = np.array(
            lstm_sequence,
            dtype=np.float32
        )

        # ----------------------------------------------------
        # Scale
        # ----------------------------------------------------

        scaled_sequence = scaler.transform(
            sequence
        )

        # ----------------------------------------------------
        # Shape:
        # (1, TIME_STEPS, 4)
        # ----------------------------------------------------

        model_input = np.expand_dims(
            scaled_sequence,
            axis=0
        )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        probabilities = model.predict(
            model_input,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        confidence = float(
            probabilities[predicted_index] * 100
        )

        prediction = encoder.inverse_transform(
            [predicted_index]
        )[0]

        prediction = str(prediction)

    except Exception as e:

        print()
        print("PREDICTION ERROR:")
        print(e)
        print()

        return (
            "ERROR",
            0.0,
            "Prediction error"
        )

    # --------------------------------------------------------
    # Reasons
    # --------------------------------------------------------

    reasons = []

    if voltage > 250:

        reasons.append(
            "High voltage"
        )

    elif voltage < 190:

        reasons.append(
            "Low voltage"
        )

    if current > 10:

        reasons.append(
            "High current"
        )

    if temperature > 50:

        reasons.append(
            "High temperature"
        )

    if gas > 2500:

        reasons.append(
            "High gas level"
        )

    if reasons:

        reason = " + ".join(reasons)

    else:

        reason = (
            "Sensor values are within "
            "the expected range"
        )

    return (
        prediction,
        confidence,
        reason
    )


# ============================================================
# PARSE SERIAL DATA
# ============================================================

def parse_serial_line(line):

    line = line.strip()

    if not line:

        return {}

    # ========================================================
    # DATA FORMAT
    #
    # DATA,230.50,1.25,28.06,334
    # ========================================================

    if line.upper().startswith("DATA,"):

        try:

            parts = line.split(",")

            if len(parts) == 5:

                return {

                    "voltage":
                        float(parts[1].strip()),

                    "current":
                        float(parts[2].strip()),

                    "temperature":
                        float(parts[3].strip()),

                    "gas":
                        float(parts[4].strip())

                }

        except Exception as e:

            print(
                "DATA PARSING ERROR:",
                e
            )

            return {}

    # ========================================================
    # TEXT FORMAT
    #
    # Voltage: 230.50 V | Current: 1.25 A |
    # Temperature: 28.06 C | Gas: 334
    # ========================================================

    try:

        voltage_match = re.search(
            r"Voltage\s*:\s*([-+]?\d*\.?\d+)",
            line,
            re.IGNORECASE
        )

        current_match = re.search(
            r"Current\s*:\s*([-+]?\d*\.?\d+)",
            line,
            re.IGNORECASE
        )

        temperature_match = re.search(
            r"Temperature\s*:\s*([-+]?\d*\.?\d+)",
            line,
            re.IGNORECASE
        )

        gas_match = re.search(
            r"Gas\s*:\s*([-+]?\d*\.?\d+)",
            line,
            re.IGNORECASE
        )

        values = {}

        if voltage_match:

            values["voltage"] = float(
                voltage_match.group(1)
            )

        if current_match:

            values["current"] = float(
                current_match.group(1)
            )

        if temperature_match:

            values["temperature"] = float(
                temperature_match.group(1)
            )

        if gas_match:

            values["gas"] = float(
                gas_match.group(1)
            )

        return values

    except Exception as e:

        print(
            "TEXT PARSING ERROR:",
            e
        )

        return {}


# ============================================================
# PROCESS SENSOR VALUES
# ============================================================

def process_sensor_values(values):

    global sensor_data
    global startup_complete
    global startup_time

    # ========================================================
    # GET REAL ESP32 VALUES
    # ========================================================

    voltage = float(
        values.get("voltage", 0)
    )

    current = float(
        values.get("current", 0)
    )

    temperature = float(
        values.get("temperature", 0)
    )

    gas = float(
        values.get("gas", 0)
    )

    # ========================================================
    # APPLY DEMO VALUES
    # ========================================================

    (
        voltage,
        current,
        temperature,
        gas
    ) = apply_demo_values(
        voltage,
        current,
        temperature,
        gas
    )

    # ========================================================
    # STARTUP STABILIZATION
    # ========================================================

    if startup_time is None:

        startup_time = time.time()

    elapsed = time.time() - startup_time

    remaining = max(
        0,
        int(
            STARTUP_STABILIZATION_SECONDS -
            elapsed
        )
    )

    # --------------------------------------------------------
    # STILL STABILIZING
    # --------------------------------------------------------

    if elapsed < STARTUP_STABILIZATION_SECONDS:

        startup_complete = False

        prediction = "NORMAL"

        confidence = 100.0

        reason = (
            "System stabilizing - "
            f"{remaining} seconds remaining"
        )

        led = "ON"

        buzzer = "OFF"

        # IMPORTANT:
        # Keep physical device safe during startup.

        send_esp32_command(
            "NORMAL"
        )

        with data_lock:

            sensor_data.update({

                "voltage": round(
                    voltage,
                    2
                ),

                "current": round(
                    current,
                    2
                ),

                "temperature": round(
                    temperature,
                    2
                ),

                "gas": round(
                    gas,
                    2
                ),

                "prediction": "NORMAL",

                "confidence": 100.0,

                "reason": reason,

                "led": "ON",

                "buzzer": "OFF",

                "connected": True,

                "monitoring": monitoring,

                "timestamp":
                    datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                "demo_mode": demo_mode,

                "stabilizing": True,

                "stabilization_remaining":
                    remaining

            })

        print(
            f"STABILIZING... "
            f"{remaining}s remaining"
        )

        # Save each received sensor reading, including stabilization period.
        save_live_data(
            voltage=voltage,
            current=current,
            temperature=temperature,
            gas=gas,
            prediction="NORMAL",
            confidence=100.0,
            is_demo=demo_mode
        )

        return

    # ========================================================
    # STABILIZATION COMPLETE
    # ========================================================

    if not startup_complete:

        startup_complete = True

        print()
        print(
            "========================================"
        )
        print(
            "20 SECOND STABILIZATION COMPLETE"
        )
        print(
            "LSTM PREDICTION STARTING"
        )
        print(
            "========================================"
        )
        print()

    # ========================================================
    # LSTM PREDICTION
    # ========================================================

    prediction, confidence, reason = make_prediction(

        voltage,
        current,
        temperature,
        gas

    )

    prediction_upper = str(
        prediction
    ).upper()

    # ========================================================
    # HARD SAFETY OVERRIDE
    # ========================================================
    #
    # These values force FIRE RISK.
    #
    # This is useful because the ML model should not be
    # allowed to ignore clearly dangerous sensor readings.
    #
    # ========================================================

    hardware_fire_risk = False

    if temperature > 50:

        hardware_fire_risk = True

    if current > 15:

        hardware_fire_risk = True

    if voltage > 280:

        hardware_fire_risk = True

    if voltage < 170:

        hardware_fire_risk = True

    if gas > 2500:

        hardware_fire_risk = True

    # ========================================================
    # FORCE FIRE RISK
    # ========================================================

    if hardware_fire_risk:

        prediction = "FIRE RISK"

        prediction_upper = "FIRE RISK"

        confidence = max(
            confidence,
            95.0
        )

        reasons = []

        if voltage > 280:

            reasons.append(
                "Dangerously high voltage"
            )

        elif voltage < 170:

            reasons.append(
                "Dangerously low voltage"
            )

        if current > 15:

            reasons.append(
                "Dangerously high current"
            )

        if temperature > 50:

            reasons.append(
                "High temperature"
            )

        if gas > 2500:

            reasons.append(
                "High gas level"
            )

        reason = " + ".join(reasons)

    # ========================================================
    # HARDWARE STATUS
    # ========================================================

    if "FIRE" in prediction_upper:

        led = "ON"

        buzzer = "ON"

        send_esp32_command(
            "FIRE_RISK"
        )

    elif "WARNING" in prediction_upper:

        led = "ON"

        buzzer = "OFF"

        send_esp32_command(
            "WARNING"
        )

    else:

        led = "OFF"

        buzzer = "OFF"

        send_esp32_command(
            "NORMAL"
        )

    # ========================================================
    # UPDATE DASHBOARD
    # ========================================================

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with data_lock:

        sensor_data.update({

            "voltage":
                round(
                    voltage,
                    2
                ),

            "current":
                round(
                    current,
                    2
                ),

            "temperature":
                round(
                    temperature,
                    2
                ),

            "gas":
                round(
                    gas,
                    2
                ),

            "prediction":
                prediction,

            "confidence":
                round(
                    confidence,
                    2
                ),

            "reason":
                reason,

            "led":
                led,

            "buzzer":
                buzzer,

            "connected":
                True,

            "monitoring":
                monitoring,

            "timestamp":
                timestamp,

            "demo_mode":
                demo_mode,

            "stabilizing":
                False,

            "stabilization_remaining":
                0

        })

    # ========================================================
    # TERMINAL
    # ========================================================

    print()
    print(
        "========================================"
    )
    print(
        "LIVE SAFEFLAME DATA"
    )
    print(
        "========================================"
    )

    print(
        "Voltage:",
        voltage,
        "V"
    )

    print(
        "Current:",
        current,
        "A"
    )

    print(
        "Temperature:",
        temperature,
        "C"
    )

    print(
        "Gas:",
        gas
    )

    print(
        "Prediction:",
        prediction
    )

    print(
        "Confidence:",
        round(
            confidence,
            2
        ),
        "%"
    )

    print(
        "Reason:",
        reason
    )

    print(
        "LED:",
        led
    )

    print(
        "BUZZER:",
        buzzer
    )

    print(
        "Demo Mode:",
        "ON" if demo_mode else "OFF"
    )

    print(
        "========================================"
    )

    # Save the sensor values and corresponding LSTM prediction.
    save_live_data(
        voltage=voltage,
        current=current,
        temperature=temperature,
        gas=gas,
        prediction=prediction,
        confidence=confidence,
        is_demo=demo_mode
    )


# ============================================================
# SERIAL READER
# ============================================================

def serial_reader():

    global serial_connection
    global monitoring
    global startup_time
    global startup_complete

    if serial is None:

        print(
            "Serial unavailable."
        )

        return

    try:

        print()
        print(
            f"Connecting to ESP32 on "
            f"{SERIAL_PORT}..."
        )

        serial_connection = serial.Serial(

            SERIAL_PORT,

            BAUD_RATE,

            timeout=1

        )

        print(
            "CONNECTED TO ESP32"
        )

        # ----------------------------------------------------
        # ESP32 resets when serial opens
        # ----------------------------------------------------

        time.sleep(3)

        try:

            serial_connection.reset_input_buffer()

        except Exception:

            pass

        # ----------------------------------------------------
        # Start 20 second timer
        # ----------------------------------------------------

        startup_time = time.time()

        startup_complete = False

        # ----------------------------------------------------
        # Immediately send NORMAL
        # ----------------------------------------------------

        send_esp32_command(
            "NORMAL"
        )

        with data_lock:

            sensor_data.update({

                "connected": True,

                "prediction": "NORMAL",

                "confidence": 100.0,

                "reason":
                    "20-second startup stabilization",

                "led": "ON",

                "buzzer": "OFF",

                "stabilizing": True,

                "stabilization_remaining":
                    STARTUP_STABILIZATION_SECONDS

            })

        # ====================================================
        # SERIAL LOOP
        # ====================================================

        while monitoring:

            try:

                raw_line = (
                    serial_connection.readline()
                )

                if not raw_line:

                    continue

                line = raw_line.decode(
                    "utf-8",
                    errors="ignore"
                ).strip()

                if not line:

                    continue

                print(
                    "ESP32 >>",
                    line
                )

                values = parse_serial_line(
                    line
                )

                required_keys = {

                    "voltage",
                    "current",
                    "temperature",
                    "gas"

                }

                if required_keys.issubset(
                    values.keys()
                ):

                    process_sensor_values(
                        values
                    )

            except Exception as e:

                print(
                    "SERIAL READ ERROR:",
                    e
                )

    except Exception as e:

        print()
        print(
            "ESP32 CONNECTION ERROR:"
        )

        print(e)

        print()

        with data_lock:

            sensor_data.update({

                "connected": False,

                "prediction": "WAITING",

                "confidence": 0.0,

                "reason":
                    "ESP32 disconnected",

                "led": "OFF",

                "buzzer": "OFF"

            })

    finally:

        with data_lock:

            sensor_data[
                "connected"
            ] = False

        if serial_connection:

            try:

                serial_connection.close()

            except Exception:

                pass

        serial_connection = None


# ============================================================
# DEMO KEYBOARD CONTROL
# ============================================================

def demo_keyboard():

    global demo_mode

    global demo_voltage_offset
    global demo_current_offset
    global demo_temperature_offset
    global demo_gas_offset

    print()
    print(
        "================================================"
    )
    print(
        "          SAFEFLAME DEMO CONTROL"
    )
    print(
        "================================================"
    )
    print()
    print(
        "D = Toggle Demo Mode"
    )
    print()
    print(
        "V = Voltage +50 V"
    )

    print(
        "v = Voltage -50 V"
    )

    print()
    print(
        "C = Current +1 A"
    )

    print(
        "c = Current -1 A"
    )

    print()
    print(
        "T = Temperature +15 C"
    )

    print(
        "t = Temperature -15 C"
    )

    print()
    print(
        "G = Gas +100"
    )

    print(
        "g = Gas -100"
    )

    print()
    print(
        "R = Reset Demo Values"
    )

    print()
    print(
        "================================================"
    )
    print()

    while True:

        try:

            key = input(
                "Demo Control > "
            ).strip()

        except (
            EOFError,
            KeyboardInterrupt
        ):

            break

        if not key:

            continue

        key = key[0]

        # ====================================================
        # TOGGLE DEMO
        # ====================================================

        if key.lower() == "d":

            demo_mode = not demo_mode

            with data_lock:

                sensor_data[
                    "demo_mode"
                ] = demo_mode

            if demo_mode:

                print()
                print(
                    ">>> DEMO MODE ON"
                )
                print()

            else:

                print()
                print(
                    ">>> DEMO MODE OFF"
                )
                print()

        # ====================================================
        # VOLTAGE
        # ====================================================

        elif key == "V":

            demo_voltage_offset += (
                DEMO_VOLTAGE_STEP
            )

            print(
                "Voltage offset:",
                demo_voltage_offset,
                "V"
            )

        elif key == "v":

            demo_voltage_offset -= (
                DEMO_VOLTAGE_STEP
            )

            print(
                "Voltage offset:",
                demo_voltage_offset,
                "V"
            )

        # ====================================================
        # CURRENT
        # ====================================================

        elif key == "C":

            demo_current_offset += (
                DEMO_CURRENT_STEP
            )

            print(
                "Current offset:",
                demo_current_offset,
                "A"
            )

        elif key == "c":

            demo_current_offset -= (
                DEMO_CURRENT_STEP
            )

            print(
                "Current offset:",
                demo_current_offset,
                "A"
            )

        # ====================================================
        # TEMPERATURE
        # ====================================================

        elif key == "T":

            demo_temperature_offset += (
                DEMO_TEMPERATURE_STEP
            )

            print(
                "Temperature offset:",
                demo_temperature_offset,
                "C"
            )

        elif key == "t":

            demo_temperature_offset -= (
                DEMO_TEMPERATURE_STEP
            )

            print(
                "Temperature offset:",
                demo_temperature_offset,
                "C"
            )

        # ====================================================
        # GAS
        # ====================================================

        elif key == "G":

            demo_gas_offset += (
                DEMO_GAS_STEP
            )

            print(
                "Gas offset:",
                demo_gas_offset
            )

        elif key == "g":

            demo_gas_offset -= (
                DEMO_GAS_STEP
            )

            print(
                "Gas offset:",
                demo_gas_offset
            )

        # ====================================================
        # RESET
        # ====================================================

        elif key.lower() == "r":

            demo_voltage_offset = 0.0

            demo_current_offset = 0.0

            demo_temperature_offset = 0.0

            demo_gas_offset = 0.0

            print()
            print(
                ">>> DEMO VALUES RESET"
            )
            print()

        else:

            print(
                "Unknown command."
            )


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# LIVE
# ============================================================

@app.route("/live")
def live():

    return render_template(
        "live.html"
    )


# ============================================================
# PREDICTION
# ============================================================

@app.route("/prediction")
def prediction():

    return render_template(
        "prediction.html"
    )


# ============================================================
# ALERTS
# ============================================================

@app.route("/alerts")
def alerts():

    return render_template(
        "alerts.html"
    )


# ============================================================
# ACCURACY
# ============================================================

@app.route("/accuracy")
def accuracy():

    return render_template(
        "accuracy.html"
    )


# ============================================================
# HISTORY
# ============================================================

@app.route("/history")
def history():

    return render_template(
        "history.html"
    )


# ============================================================
# DOWNLOAD REAL-TIME SENSOR HISTORY (CSV)
# ============================================================

@app.route("/download-live-data")
def download_live_data():

    if not os.path.exists(LIVE_DATA_FILE):
        initialize_live_csv()

    return send_file(
        LIVE_DATA_FILE,
        as_attachment=True,
        download_name="safeflame_live_data.csv",
        mimetype="text/csv"
    )


# ============================================================
# SENSOR API
# ============================================================

@app.route("/api/sensor")
def api_sensor():

    with data_lock:

        data = dict(
            sensor_data
        )

    data[
        "monitoring"
    ] = monitoring

    data[
        "demo_mode"
    ] = demo_mode

    return jsonify(
        data
    )


# ============================================================
# ALERTS API
# ============================================================

@app.route("/api/alerts")
def api_alerts():

    with data_lock:

        current = dict(
            sensor_data
        )

    alerts = []

    prediction = str(
        current.get(
            "prediction",
            ""
        )
    ).upper()

    if "FIRE" in prediction:

        alerts.append({

            "type": "FIRE RISK",

            "time":
                current.get(
                    "timestamp",
                    "--"
                ),

            "voltage":
                current.get(
                    "voltage",
                    0
                ),

            "current":
                current.get(
                    "current",
                    0
                ),

            "temperature":
                current.get(
                    "temperature",
                    0
                ),

            "gas":
                current.get(
                    "gas",
                    0
                ),

            "confidence":
                current.get(
                    "confidence",
                    0
                )

        })

    elif "WARNING" in prediction:

        alerts.append({

            "type": "WARNING",

            "time":
                current.get(
                    "timestamp",
                    "--"
                ),

            "voltage":
                current.get(
                    "voltage",
                    0
                ),

            "current":
                current.get(
                    "current",
                    0
                ),

            "temperature":
                current.get(
                    "temperature",
                    0
                ),

            "gas":
                current.get(
                    "gas",
                    0
                ),

            "confidence":
                current.get(
                    "confidence",
                    0
                )

        })

    return jsonify(
        alerts
    )


# ============================================================
# START MONITORING
# ============================================================

@app.route(
    "/api/start",
    methods=["POST"]
)
def start_monitoring():

    global monitoring
    global serial_thread
    global lstm_sequence
    global startup_time
    global startup_complete

    if monitoring:

        return jsonify({

            "success": True,

            "message":
                "Monitoring already running"

        })

    # --------------------------------------------------------
    # Reset
    # --------------------------------------------------------

    lstm_sequence = []

    startup_time = None

    startup_complete = False

    monitoring = True

    with data_lock:

        sensor_data.update({

            "monitoring": True,

            "connected": False,

            "prediction": "WAITING",

            "confidence": 0.0,

            "reason":
                "Connecting to ESP32...",

            "led": "OFF",

            "buzzer": "OFF",

            "stabilizing": True,

            "stabilization_remaining":
                STARTUP_STABILIZATION_SECONDS

        })

    # --------------------------------------------------------
    # Start serial thread
    # --------------------------------------------------------

    serial_thread = threading.Thread(

        target=serial_reader,

        daemon=True

    )

    serial_thread.start()

    return jsonify({

        "success": True,

        "message":
            "Monitoring started"

    })


# ============================================================
# STOP MONITORING
# ============================================================

@app.route(
    "/api/stop",
    methods=["POST"]
)
def stop_monitoring():

    global monitoring

    monitoring = False

    # IMPORTANT:
    # Tell ESP32 to return to safe state.

    send_esp32_command(
        "NORMAL"
    )

    with data_lock:

        sensor_data.update({

            "monitoring": False,

            "connected": False,

            "prediction": "STOPPED",

            "confidence": 0.0,

            "reason":
                "Monitoring stopped",

            "led": "OFF",

            "buzzer": "OFF",

            "stabilizing": False,

            "stabilization_remaining": 0

        })

    return jsonify({

        "success": True,

        "message":
            "Monitoring stopped"

    })


# ============================================================
# METRICS API
# ============================================================

@app.route("/api/metrics")
def api_metrics():

    try:

        with open(
            METRICS_FILE,
            "r"
        ) as file:

            metrics = json.load(
                file
            )

        return jsonify(
            metrics
        )

    except Exception as e:

        return jsonify({

            "error":
                str(e)

        }), 500


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    initialize_live_csv()

    print()
    print(
        "========================================"
    )

    print(
        "             SAFEFLAME AI"
    )

    print(
        "========================================"
    )

    print()

    print(
        "Dashboard:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print()

    print(
        "Startup stabilization:",
        STARTUP_STABILIZATION_SECONDS,
        "seconds"
    )

    print()

    print(
        "Demo controls are available in this"
    )

    print(
        "same terminal."
    )

    print()

    # --------------------------------------------------------
    # START DEMO KEYBOARD
    # --------------------------------------------------------

    demo_thread = threading.Thread(

        target=demo_keyboard,

        daemon=True

    )

    demo_thread.start()

    # --------------------------------------------------------
    # START FLASK
    # --------------------------------------------------------

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False,

        threaded=True,

        use_reloader=False

    )