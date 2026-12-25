import os
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import MinMaxScaler, LabelEncoder


# ============================================================
# SAFEFLAME DATA PREPROCESSING
# ============================================================


# ============================================================
# FILE SETTINGS
# ============================================================

DATASET = "safeflame_dataset.xlsx"

SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "label_encoder.pkl"

PREPROCESSED_FILE = "preprocessed_safeflame_data.csv"


# ============================================================
# FEATURES
# ============================================================

FEATURES = [

    "Voltage",
    "Current",
    "Temperature",
    "Gas"

]

LABEL_COLUMN = "Label"


# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(DATASET):

    print("ERROR: Dataset not found.")

    print(
        "Put the Excel dataset in the same folder as preprocess.py"
    )

    exit()


# ============================================================
# LOAD DATASET
# ============================================================

print()

print("========================================")

print("      SAFEFLAME DATA PREPROCESSING")

print("========================================")


print("\nLoading dataset...")

df = pd.read_excel(DATASET)


print("Original dataset shape:")

print(df.shape)


print("\nDataset columns:")

print(df.columns.tolist())


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = FEATURES + [LABEL_COLUMN]


if not all(

    column in df.columns

    for column in required_columns

):

    print("\nERROR: Dataset columns are incorrect.")

    print(
        "Required columns:"
    )

    print(required_columns)

    exit()


# ============================================================
# SELECT REQUIRED COLUMNS
# ============================================================

df = df[

    FEATURES + [LABEL_COLUMN]

]


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\nChecking missing values...")

print(

    df.isnull().sum()

)


# ============================================================
# REMOVE MISSING VALUES
# ============================================================

rows_before = len(df)


df = df.dropna()


rows_after = len(df)


print()

print(

    "Rows before removing missing values:",

    rows_before

)


print(

    "Rows after removing missing values:",

    rows_after

)


# ============================================================
# REMOVE DUPLICATES
# ============================================================

rows_before_duplicates = len(df)


df = df.drop_duplicates()


rows_after_duplicates = len(df)


print()

print(

    "Duplicate rows removed:",

    rows_before_duplicates -

    rows_after_duplicates

)


# ============================================================
# CONVERT SENSOR VALUES TO NUMERIC
# ============================================================

for feature in FEATURES:

    df[feature] = pd.to_numeric(

        df[feature],

        errors="coerce"

    )


# Remove rows that became invalid

df = df.dropna()


# ============================================================
# DISPLAY DATA INFORMATION
# ============================================================

print()

print("========================================")

print("DATASET INFORMATION")

print("========================================")


print()

print("Final number of rows:", len(df))


print()

print("Feature statistics:")


print(

    df[FEATURES].describe()

)


print()

print("Class distribution:")


print(

    df[LABEL_COLUMN].value_counts()

)


# ============================================================
# EXTRACT FEATURES
# ============================================================

X = df[FEATURES].values


# ============================================================
# EXTRACT LABELS
# ============================================================

y_text = df[

    LABEL_COLUMN

].values


# ============================================================
# LABEL ENCODING
# ============================================================

print()

print("========================================")

print("LABEL ENCODING")

print("========================================")


encoder = LabelEncoder()


y = encoder.fit_transform(

    y_text

)


print()

print("Classes:")

print(

    list(

        encoder.classes_

    )

)


print()

print("Encoded labels:")


for index, class_name in enumerate(

    encoder.classes_

):

    print(

        class_name,

        "->",

        index

    )


# ============================================================
# NORMALIZATION
# ============================================================

print()

print("========================================")

print("FEATURE NORMALIZATION")

print("========================================")


scaler = MinMaxScaler()


X_scaled = scaler.fit_transform(

    X

)


print()

print(

    "All sensor features normalized using Min-Max Scaling."

)


print(

    "Normalized range: 0 to 1"

)


# ============================================================
# CREATE PREPROCESSED DATAFRAME
# ============================================================

processed_df = pd.DataFrame(

    X_scaled,

    columns=FEATURES

)


processed_df["Label"] = y


# ============================================================
# SAVE PREPROCESSED DATA
# ============================================================

processed_df.to_csv(

    PREPROCESSED_FILE,

    index=False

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
# DISPLAY SAMPLE DATA
# ============================================================

print()

print("========================================")

print("PREPROCESSED DATA SAMPLE")

print("========================================")


print()

print(

    processed_df.head()

)


# ============================================================
# COMPLETED
# ============================================================

print()

print("========================================")

print("PREPROCESSING COMPLETED SUCCESSFULLY")

print("========================================")


print()

print("Files created:")

print()

print(

    "1.",

    PREPROCESSED_FILE

)


print(

    "2.",

    SCALER_FILE

)


print(

    "3.",

    ENCODER_FILE

)


print()

print(

    "The data is now cleaned, encoded and normalized."

)


print(

    "This preprocessed data can be used for LSTM model training."

)

print()