import os
import random
import json

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# SAFEFLAME LSTM TRAINING - FINAL VERSION
# ============================================================

DATASET = "safeflame_dataset.xlsx"

MODEL_FILE = "fire_prediction_lstm.keras"
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "label_encoder.pkl"
METRICS_FILE = "metrics.json"
CONFUSION_FILE = "confusion_matrix.png"

TIME_STEPS = 10
RANDOM_SEED = 42


# ============================================================
# RANDOM SEEDS
# ============================================================

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "Voltage",
    "Current",
    "Temperature",
    "Gas"
]

TARGET = "Label"


# ============================================================
# LOAD DATASET
# ============================================================

print("\n======================================")
print("        SAFEFLAME LSTM TRAINING")
print("======================================")

print("\nLoading dataset...")

if not os.path.exists(DATASET):
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATASET}\n\n"
        "Put the Excel file in the same folder as this Python file."
    )

df = pd.read_excel(DATASET)

print("\nDataset columns:")
print(df.columns)

print("\nDataset shape:")
print(df.shape)


# ============================================================
# CHECK COLUMNS
# ============================================================

for column in FEATURES + [TARGET]:

    if column not in df.columns:

        raise ValueError(
            f"Required column '{column}' not found."
        )


# ============================================================
# CLEAN DATA
# ============================================================

df = df.dropna(
    subset=FEATURES + [TARGET]
).reset_index(drop=True)


# ============================================================
# SHOW LABEL DISTRIBUTION
# ============================================================

print("\n======================================")
print("LABEL DISTRIBUTION")
print("======================================")

print(
    df[TARGET].value_counts()
)


# ============================================================
# INPUT DATA
# ============================================================

X_raw = df[FEATURES].astype(float).values

y_raw = df[TARGET].astype(str).values


# ============================================================
# LABEL ENCODER
# ============================================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(
    y_raw
)

print("\nClasses:")
print(
    encoder.classes_
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(

    X_raw,

    y_encoded,

    test_size=0.20,

    random_state=RANDOM_SEED,

    stratify=y_encoded
)


# ============================================================
# SCALE
#
# IMPORTANT:
# Fit scaler ONLY using training data.
# ============================================================

scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(
    X_train_raw
)

X_test_scaled = scaler.transform(
    X_test_raw
)


# ============================================================
# CREATE REALISTIC LSTM SEQUENCES
#
# Each sensor state is repeated across 10 time steps.
# Small temporal movement is added.
#
# The FINAL timestep always contains the exact sensor value.
# ============================================================

def create_lstm_sequences(
    X_data,
    y_data,
    time_steps=10
):

    X_sequences = []
    y_sequences = []

    for row, label in zip(
        X_data,
        y_data
    ):

        sequence = np.zeros(
            (
                time_steps,
                len(FEATURES)
            ),
            dtype=np.float32
        )

        # Start with the current sensor state
        sequence[:] = row

        # Create a gradual movement toward
        # the actual sensor state.
        #
        # This avoids completely identical
        # artificial time steps.

        for t in range(time_steps):

            progress = (
                t + 1
            ) / time_steps

            # Very small variation
            noise = np.random.normal(
                0,
                0.003,
                len(FEATURES)
            )

            sequence[t] = (
                row
                + noise * (1 - progress)
            )

        # IMPORTANT:
        # Last timestep is exact sensor value.
        sequence[-1] = row

        # Keep values between 0 and 1
        sequence = np.clip(
            sequence,
            0.0,
            1.0
        )

        X_sequences.append(
            sequence
        )

        y_sequences.append(
            label
        )

    return (
        np.array(
            X_sequences,
            dtype=np.float32
        ),
        np.array(
            y_sequences,
            dtype=np.int32
        )
    )


# ============================================================
# CREATE SEQUENCES
# ============================================================

X_train, y_train = create_lstm_sequences(
    X_train_scaled,
    y_train_raw,
    TIME_STEPS
)

X_test, y_test = create_lstm_sequences(
    X_test_scaled,
    y_test_raw,
    TIME_STEPS
)


print("\n======================================")
print("SEQUENCE INFORMATION")
print("======================================")

print(
    "Training shape:",
    X_train.shape
)

print(
    "Testing shape:",
    X_test.shape
)


# ============================================================
# BUILD LSTM
# ============================================================

print("\n======================================")
print("BUILDING LSTM")
print("======================================")


model = Sequential([

    Input(
        shape=(
            TIME_STEPS,
            len(FEATURES)
        )
    ),

    LSTM(
        64,
        return_sequences=True
    ),

    Dropout(
        0.20
    ),

    LSTM(
        32
    ),

    Dropout(
        0.20
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        len(encoder.classes_),
        activation="softmax"
    )

])


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


# ============================================================
# MODEL SUMMARY
# ============================================================

model.summary()


# ============================================================
# EARLY STOPPING
# ============================================================

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=8,

    restore_best_weights=True,

    verbose=1

)


# ============================================================
# TRAIN
# ============================================================

print("\n======================================")
print("STARTING LSTM TRAINING")
print("======================================\n")


history = model.fit(

    X_train,

    y_train,

    validation_split=0.20,

    epochs=50,

    batch_size=32,

    callbacks=[
        early_stopping
    ],

    shuffle=True,

    verbose=1

)


# ============================================================
# TEST PREDICTION
# ============================================================

print("\n======================================")
print("TESTING MODEL")
print("======================================")


probabilities = model.predict(

    X_test,

    verbose=0

)


y_pred = np.argmax(

    probabilities,

    axis=1

)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)

recall = recall_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)

f1 = f1_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)


# ============================================================
# FINAL PERFORMANCE
# ============================================================

print("\n======================================")
print("FINAL MODEL PERFORMANCE")
print("======================================")

print(
    f"\nAccuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1 Score  : {f1 * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n======================================")
print("CLASSIFICATION REPORT")
print("======================================")

print(

    classification_report(

        y_test,

        y_pred,

        target_names=encoder.classes_,

        zero_division=0

    )

)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    y_pred

)


plt.figure(

    figsize=(7, 6)

)

plt.imshow(cm)

plt.title(
    "SafeFlame LSTM Confusion Matrix"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "Actual Label"
)

plt.xticks(

    range(
        len(
            encoder.classes_
        )
    ),

    encoder.classes_,

    rotation=45

)

plt.yticks(

    range(
        len(
            encoder.classes_
        )
    ),

    encoder.classes_

)


for i in range(
    cm.shape[0]
):

    for j in range(
        cm.shape[1]
    ):

        plt.text(

            j,

            i,

            cm[i, j],

            ha="center",

            va="center"

        )


plt.tight_layout()


plt.savefig(

    CONFUSION_FILE,

    dpi=150

)

plt.close()


# ============================================================
# SAVE METRICS
# ============================================================

metrics = {

    "accuracy":
        float(accuracy),

    "precision":
        float(precision),

    "recall":
        float(recall),

    "f1_score":
        float(f1),

    "classes":
        encoder.classes_.tolist(),

    "training_accuracy":
        [
            float(x)
            for x in
            history.history[
                "accuracy"
            ]
        ],

    "validation_accuracy":
        [
            float(x)
            for x in
            history.history[
                "val_accuracy"
            ]
        ],

    "training_loss":
        [
            float(x)
            for x in
            history.history[
                "loss"
            ]
        ],

    "validation_loss":
        [
            float(x)
            for x in
            history.history[
                "val_loss"
            ]
        ]

}


with open(

    METRICS_FILE,

    "w"

) as file:

    json.dump(

        metrics,

        file,

        indent=4

    )


# ============================================================
# SAVE MODEL
# ============================================================

model.save(

    MODEL_FILE

)


# ============================================================
# SAVE SCALER
# ============================================================

joblib.dump(

    scaler,

    SCALER_FILE

)


# ============================================================
# SAVE LABEL ENCODER
# ============================================================

joblib.dump(

    encoder,

    ENCODER_FILE

)


# ============================================================
# FINISHED
# ============================================================

print("\n======================================")
print("       TRAINING COMPLETED")
print("======================================")

print(
    f"\nModel saved      : {MODEL_FILE}"
)

print(
    f"Scaler saved     : {SCALER_FILE}"
)

print(
    f"Encoder saved    : {ENCODER_FILE}"
)

print(
    f"Metrics saved    : {METRICS_FILE}"
)

print(
    f"Confusion matrix : {CONFUSION_FILE}"
)

print("\nYou can now use the generated model in app.py.")