# 🔥 SafeFlame: An IoT-Driven LSTM-Based Deep Learning Approach for Electrical Fire Risk Prediction

## 📌 Project Overview
SafeFlame is an IoT-based electrical fire risk prediction system that uses sensor data and LSTM deep learning to identify potential electrical fire risks. It monitors electrical parameters and provides early warnings through a web dashboard.

## 🎯 Objectives
- Monitor electrical conditions in real time.
- Predict potential electrical fire risks.
- Provide early alerts for abnormal conditions.
- Improve electrical safety through IoT and deep learning.

## 🛠️ Technologies Used

**Hardware:**
- ESP32 DevKit V1
- ZMPT101B Voltage Sensor
- ACS712 Current Sensor
- MQ-135 Gas Sensor
- DS18B20 Temperature Sensor

**Software:**
- Python
- Flask
- TensorFlow / Keras
- LSTM Deep Learning
- HTML, CSS, JavaScript
- Pandas and NumPy

## ⚙️ Key Features
- Real-time sensor monitoring.
- LSTM-based fire risk prediction.
- Normal, Warning, and Fire Risk classification.
- Web-based dashboard.
- Sensor reading history.
- Visual representation of system performance.

## 🏗️ System Architecture
1. Sensors collect electrical and environmental readings.
2. ESP32 collects sensor data.
3. Sensor readings are processed using Python.
4. The trained LSTM model predicts the risk level.
5. Flask displays the results on the web dashboard.

## 📂 Project Structure
- `app.py` – Flask application.
- `train_lstm.py` – LSTM model training.
- `preprocess.py` – Data preprocessing.
- `fire_prediction_lstm.keras` – Trained model.
- `scaler.pkl` – Feature scaler.
- `label_encoder.pkl` – Label encoder.
- `metrics.json` – Model evaluation metrics.
- `templates/` – HTML pages.
- `static/` – CSS, JavaScript and images.
- `safeflame_dataset.xlsx` – Dataset.

## 🚀 How to Run

1. Clone the repository:
   `git clone https://github.com/NagashreeKN20/SafeFlame.git`

2. Open the project folder.

3. Install the required Python libraries:
   `pip install flask pandas numpy tensorflow scikit-learn openpyxl`

4. Run the application:
   `python app.py`

5. Open the local URL displayed in the terminal.

## 📊 Model Evaluation
The project uses evaluation metrics such as accuracy, precision, recall and F1-score to assess the LSTM model performance.

## 🎓 Project Type
Final Year Engineering Project



GitHub: https://github.com/NagashreeKN20

---
*SafeFlame – Towards safer electrical environments through IoT and Deep Learning.*
