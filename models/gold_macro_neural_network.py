# ==========================================================
# GOLD PRICE MOVEMENT PREDICTION USING LSTM
# VERSION 3
# PART 1 : DATA LOADING
# ==========================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

from sklearn.utils.class_weight import compute_class_weight

# ==========================================================
# FILE PATHS
# ==========================================================

GOLD_FILE = "gold_prices.csv"
BOND_FILE = "10 year bond.csv"
CPI_FILE = "CPIAUCSL.csv"
FED_FILE = "FEDFUNDS.csv"

START_DATE = "2010-01-01"

# ==========================================================
# LOAD GOLD
# ==========================================================

print("\nLoading Gold Data...")

gold = pd.read_csv(GOLD_FILE)

gold["Date"] = pd.to_datetime(
    gold["Date"],
    utc=True
)

gold["Date"] = (
    gold["Date"]
    .dt.tz_localize(None)
    .dt.normalize()
)

gold = gold.rename(
    columns={
        "Open":"open",
        "High":"high",
        "Low":"low",
        "Close":"close"
    }
)

gold = gold.sort_values("Date")

gold = gold[
    gold["Date"] >= START_DATE
]

gold = gold.reset_index(drop=True)

print("Gold Shape :", gold.shape)

# ==========================================================
# LOAD BOND
# ==========================================================

print("\nLoading Bond Data...")

bond = pd.read_csv(BOND_FILE)

bond["DATE"] = pd.to_datetime(
    bond["DATE"]
)

bond = bond.rename(
    columns={
        "DATE":"Date",
        "DGS10":"bond10"
    }
)

bond = bond.sort_values("Date")

print("Bond Shape :", bond.shape)

# ==========================================================
# LOAD CPI
# ==========================================================

print("\nLoading CPI Data...")

cpi = pd.read_csv(CPI_FILE)

cpi["DATE"] = pd.to_datetime(
    cpi["DATE"]
)

cpi = cpi.rename(
    columns={
        "DATE":"Date",
        "CPIAUCSL":"cpi"
    }
)

cpi = cpi.sort_values("Date")

print("CPI Shape :", cpi.shape)

# ==========================================================
# LOAD FED
# ==========================================================

print("\nLoading FED Data...")

fed = pd.read_csv(FED_FILE)

fed["DATE"] = pd.to_datetime(
    fed["DATE"]
)

fed = fed.rename(
    columns={
        "DATE":"Date",
        "FEDFUNDS":"fed"
    }
)

fed = fed.sort_values("Date")

print("FED Shape :", fed.shape)

# ==========================================================
# MERGE DATASETS
# ==========================================================

df = pd.merge_asof(
    gold,
    bond,
    on="Date",
    direction="backward"
)

df = pd.merge_asof(
    df,
    cpi,
    on="Date",
    direction="backward"
)

df = pd.merge_asof(
    df,
    fed,
    on="Date",
    direction="backward"
)

# ==========================================================
# CLEAN DATA
# ==========================================================

df = df.ffill()

df = df.dropna()

df = df.reset_index(drop=True)

# ==========================================================
# INFORMATION
# ==========================================================

print("\n==============================")
print("Merged Dataset")
print("==============================")

print("\nShape :", df.shape)

print("\nColumns\n")

print(df.columns.tolist())

print("\nMissing Values\n")

print(df.isnull().sum())

print("\nFirst Rows\n")

print(df.head())

print("\nLast Rows\n")

print(df.tail())

print("\n==============================")
print("Data Loaded Successfully")
print("==============================")

# ==========================================================
# PART 2 : FEATURE ENGINEERING
# ==========================================================

print("\n==============================")
print("Creating Features...")
print("==============================")

# ==========================================================
# PRICE FEATURES
# ==========================================================

df["range_size"] = df["high"] - df["low"]

df["body"] = abs(df["close"] - df["open"])

df["signed_body"] = df["close"] - df["open"]

df["body_ratio"] = (
    df["body"] /
    df["range_size"]
)

df["signed_body_ratio"] = (
    df["signed_body"] /
    df["range_size"]
)

df["upper_wick"] = (
    df["high"] -
    np.maximum(df["open"], df["close"])
)

df["lower_wick"] = (
    np.minimum(df["open"], df["close"])
    - df["low"]
)

df["upper_wick_ratio"] = (
    df["upper_wick"] /
    df["range_size"]
)

df["lower_wick_ratio"] = (
    df["lower_wick"] /
    df["range_size"]
)

df["daily_return"] = (
    df["close"].pct_change()
)

df["range_percent"] = (
    df["range_size"] /
    df["close"]
)

# ==========================================================
# MOVING AVERAGES
# ==========================================================

df["ma5"] = (
    df["close"]
    .rolling(5)
    .mean()
)

df["ma10"] = (
    df["close"]
    .rolling(10)
    .mean()
)

df["ma20"] = (
    df["close"]
    .rolling(20)
    .mean()
)

df["ema10"] = (
    df["close"]
    .ewm(span=10, adjust=False)
    .mean()
)

df["ema20"] = (
    df["close"]
    .ewm(span=20, adjust=False)
    .mean()
)

# ==========================================================
# ATR
# ==========================================================

tr1 = df["high"] - df["low"]

tr2 = abs(
    df["high"] -
    df["close"].shift(1)
)

tr3 = abs(
    df["low"] -
    df["close"].shift(1)
)

true_range = pd.concat(
    [tr1, tr2, tr3],
    axis=1
).max(axis=1)

df["atr14"] = (
    true_range
    .rolling(14)
    .mean()
)

# ==========================================================
# VOLATILITY
# ==========================================================

df["volatility10"] = (
    df["daily_return"]
    .rolling(10)
    .std()
)

df["volatility20"] = (
    df["daily_return"]
    .rolling(20)
    .std()
)

# ==========================================================
# MOMENTUM
# ==========================================================

df["momentum5"] = (
    df["close"] -
    df["close"].shift(5)
)

df["momentum10"] = (
    df["close"] -
    df["close"].shift(10)
)

# ==========================================================
# BOND FEATURES
# ==========================================================

df["bond_return"] = (
    df["bond10"].pct_change()
)

df["bond_return5"] = (
    df["bond10"].pct_change(5)
)

df["bond_momentum"] = (
    df["bond10"] -
    df["bond10"].shift(5)
)

df["bond_volatility"] = (
    df["bond10"]
    .rolling(10)
    .std()
)

# ==========================================================
# CPI FEATURES
# ==========================================================

df["cpi_change"] = (
    df["cpi"].pct_change()
)

df["cpi_momentum"] = (
    df["cpi"] -
    df["cpi"].shift(3)
)

# ==========================================================
# FED FEATURES
# ==========================================================

df["fed_change"] = (
    df["fed"].diff()
)

df["fed_changed"] = (
    df["fed_change"] != 0
).astype(int)

# ==========================================================
# RELATIONSHIP FEATURES
# ==========================================================

df["gold_bond_ratio"] = (
    df["close"] /
    df["bond10"]
)

df["gold_cpi_ratio"] = (
    df["close"] /
    df["cpi"]
)

df["gold_fed_ratio"] = (
    df["close"] /
    (df["fed"] + 0.01)
)

df["real_rate_proxy"] = (
    df["bond10"] -
    df["cpi_change"]
)

# ==========================================================
# MAJORITY VOTE TARGET
# ==========================================================

future1 = np.sign(
    df["close"].shift(-1) -
    df["close"]
)

future2 = np.sign(
    df["close"].shift(-2) -
    df["close"]
)

future3 = np.sign(
    df["close"].shift(-3) -
    df["close"]
)

vote = (
    future1 +
    future2 +
    future3
)

df["target"] = np.where(
    vote >= 2,
    2,
    np.where(
        vote <= -2,
        0,
        1
    )
)

# ==========================================================
# CLEAN DATA
# ==========================================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna()

df = df.reset_index(drop=True)

# ==========================================================
# FEATURES
# ==========================================================

features = [

    "range_percent",
    "signed_body",
    "signed_body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",

    "ma5",
    "ma10",
    "ma20",

    "ema10",
    "ema20",

    "atr14",

    "volatility10",
    "volatility20",

    "momentum5",
    "momentum10",

    "bond_return",
    "bond_return5",
    "bond_momentum",
    "bond_volatility",

    "cpi_change",
    "cpi_momentum",

    "fed_change",
    "fed_changed",

    "gold_bond_ratio",
    "gold_cpi_ratio",
    "gold_fed_ratio",

    "real_rate_proxy"

]

print("\n==============================")
print("Feature Engineering Complete")
print("==============================")

print("\nDataset Shape :", df.shape)

print("\nNumber of Features :", len(features))

print("\nTarget Distribution\n")

print(df["target"].value_counts().sort_index())

print("\nFeatures\n")

print(features)

# ==========================================================
# PART 3A : ROLLING WINDOW PREPARATION
# ==========================================================

print("\n==============================")
print("Preparing Rolling Window Dataset...")
print("==============================")

WINDOW_SIZE = 6
SEQUENCE_LENGTH = 20

years = sorted(df["Date"].dt.year.unique())

print("\nAvailable Years")
print(years)

results = []

# ==========================================================
# LOOP THROUGH EACH TEST YEAR
# ==========================================================

for test_year in years:

    train_start = test_year - WINDOW_SIZE
    train_end = test_year - 1

    # Skip if insufficient history
    if train_start < years[0]:
        continue

    print("\n" + "=" * 60)
    print(f"TRAIN : {train_start} - {train_end}")
    print(f"TEST  : {test_year}")
    print("=" * 60)

    # ------------------------------------------------------
    # TRAIN DATA
    # ------------------------------------------------------

    train_df = df[
        (df["Date"].dt.year >= train_start) &
        (df["Date"].dt.year <= train_end)
    ].copy()

    # ------------------------------------------------------
    # TEST DATA
    # ------------------------------------------------------

    test_df = df[
        df["Date"].dt.year == test_year
    ].copy()

    # Skip empty years

    if len(train_df) == 0 or len(test_df) == 0:
        print("Skipped")
        continue

    print(f"Training Samples : {len(train_df)}")
    print(f"Testing Samples  : {len(test_df)}")

    # ------------------------------------------------------
    # FEATURE MATRICES
    # ------------------------------------------------------

    X_train_raw = train_df[features].values
    y_train = train_df["target"].values

    X_test_raw = test_df[features].values
    y_test = test_df["target"].values

    # ------------------------------------------------------
    # SCALER
    # ------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train_raw
    )

    X_test_scaled = scaler.transform(
        X_test_raw
    )

    # ------------------------------------------------------
    # CREATE TRAIN SEQUENCES
    # ------------------------------------------------------

    X_train_seq = []
    y_train_seq = []

    for i in range(SEQUENCE_LENGTH, len(X_train_scaled)):

        X_train_seq.append(
            X_train_scaled[
                i-SEQUENCE_LENGTH:i
            ]
        )

        y_train_seq.append(
            y_train[i]
        )

    X_train_seq = np.array(X_train_seq)
    y_train_seq = np.array(y_train_seq)

    # ------------------------------------------------------
    # CREATE TEST SEQUENCES
    # ------------------------------------------------------

    X_test_seq = []
    y_test_seq = []

    for i in range(SEQUENCE_LENGTH, len(X_test_scaled)):

        X_test_seq.append(
            X_test_scaled[
                i-SEQUENCE_LENGTH:i
            ]
        )

        y_test_seq.append(
            y_test[i]
        )

    X_test_seq = np.array(X_test_seq)
    y_test_seq = np.array(y_test_seq)

    print("Train Sequence Shape :", X_train_seq.shape)
    print("Test Sequence Shape  :", X_test_seq.shape)

    # ------------------------------------------------------
    # STORE DATA FOR PART 3B
    # ------------------------------------------------------

    results.append({

        "test_year": test_year,

        "train_start": train_start,

        "train_end": train_end,

        "X_train": X_train_seq,

        "y_train": y_train_seq,

        "X_test": X_test_seq,

        "y_test": y_test_seq,

        "scaler": scaler

    })

print("\n====================================")
print("Rolling Window Preparation Completed")
print("====================================")

print(f"\nTotal Rolling Windows : {len(results)}")

# ==========================================================
# PART 3B : TRAIN LSTM FOR EACH WINDOW
# ==========================================================

print("\n==============================")
print("Training Rolling Window Models")
print("==============================")

rolling_results = []

for window in results:

    print("\n" + "=" * 60)
    print(f"TEST YEAR : {window['test_year']}")
    print("=" * 60)

    X_train = window["X_train"]
    y_train = window["y_train"]

    X_test = window["X_test"]
    y_test = window["y_test"]

    # ------------------------------------------------------
    # CREATE TIME-DECAY SAMPLE WEIGHTS
    # ------------------------------------------------------

    train_start = window["train_start"]
    train_end = window["train_end"]

    train_dates = df[
        (df["Date"].dt.year >= train_start) &
        (df["Date"].dt.year <= train_end)
    ]["Date"].reset_index(drop=True)

    years_per_sample = []

    for i in range(SEQUENCE_LENGTH, len(train_dates)):
        years_per_sample.append(train_dates.iloc[i].year)

    years_per_sample = np.array(years_per_sample)

    sample_weights = np.zeros(len(years_per_sample))

    print("\nTraining Year Weights")

    for year in range(train_start, train_end + 1):

        weight = 1 + (year - train_start) / (train_end - train_start)

        sample_weights[years_per_sample == year] = weight

        print(f"{year} : {weight:.2f}")

    # ------------------------------------------------------
    # BUILD MODEL
    # ------------------------------------------------------

    model = Sequential()

    model.add(
        LSTM(
            64,
            return_sequences=True,
            input_shape=(X_train.shape[1], X_train.shape[2])
        )
    )

    model.add(BatchNormalization())
    model.add(Dropout(0.30))

    model.add(LSTM(32))

    model.add(Dropout(0.30))

    model.add(Dense(32, activation="relu"))

    model.add(Dropout(0.20))

    model.add(Dense(3, activation="softmax"))

    # ------------------------------------------------------
    # COMPILE
    # ------------------------------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # ------------------------------------------------------
    # CALLBACKS
    # ------------------------------------------------------

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=0
    )

    # ------------------------------------------------------
    # TRAIN
    # ------------------------------------------------------

    history = model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        validation_split=0.20,
        epochs=100,
        batch_size=32,
        callbacks=[early_stop, reduce_lr],
        verbose=0,
        shuffle=False
    )

    # ------------------------------------------------------
    # PREDICT
    # ------------------------------------------------------

    probability = model.predict(
        X_test,
        verbose=0
    )

    prediction = np.argmax(
        probability,
        axis=1
    )

    accuracy = np.mean(
        prediction == y_test
    ) * 100

    print(f"Accuracy : {accuracy:.2f}%")

    rolling_results.append({

        "year": window["test_year"],

        "accuracy": accuracy,

        "prediction": prediction,

        "probability": probability,

        "actual": y_test,

        "history": history.history

    })

print("\n===================================")
print("Rolling Training Completed")
print("===================================")

# ==========================================================
# PART 3C : FINAL EVALUATION
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt

print("\n==============================")
print("ROLLING WINDOW RESULTS")
print("==============================")

summary = []

best_accuracy = -1
best_year = None

worst_accuracy = 100
worst_year = None

# ----------------------------------------------------------
# LOOP THROUGH EACH YEAR
# ----------------------------------------------------------

for result in rolling_results:

    year = result["year"]

    accuracy = result["accuracy"]

    summary.append({

        "Test Year": year,

        "Accuracy": round(accuracy,2)

    })

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_year = year

    if accuracy < worst_accuracy:

        worst_accuracy = accuracy
        worst_year = year

    print("\n"+"="*60)

    print(f"TEST YEAR : {year}")

    print("="*60)

    print(f"Accuracy : {accuracy:.2f}%")

    print("\nClassification Report\n")

    print(

        classification_report(

            result["actual"],

            result["prediction"]

        )

    )

    print("\nConfusion Matrix\n")

    print(

        confusion_matrix(

            result["actual"],

            result["prediction"]

        )

    )

# ----------------------------------------------------------
# SUMMARY TABLE
# ----------------------------------------------------------

summary_df = pd.DataFrame(summary)

print("\n==============================")
print("YEARLY PERFORMANCE")
print("==============================")

print(summary_df)

# ----------------------------------------------------------
# OVERALL METRICS
# ----------------------------------------------------------

average_accuracy = summary_df["Accuracy"].mean()

std_accuracy = summary_df["Accuracy"].std()

print("\n==============================")
print("OVERALL PERFORMANCE")
print("==============================")

print(f"Average Accuracy : {average_accuracy:.2f}%")

print(f"Standard Deviation : {std_accuracy:.2f}")

print(f"Best Year : {best_year} ({best_accuracy:.2f}%)")

print(f"Worst Year : {worst_year} ({worst_accuracy:.2f}%)")

# ----------------------------------------------------------
# ACCURACY PLOT
# ----------------------------------------------------------

plt.figure(figsize=(10,5))

plt.plot(

    summary_df["Test Year"],

    summary_df["Accuracy"],

    marker="o",

    linewidth=2

)

plt.title("Rolling Window Accuracy")

plt.xlabel("Test Year")

plt.ylabel("Accuracy (%)")

plt.grid(True)

plt.show()

print("\n========================================")
print("ROLLING WINDOW VALIDATION COMPLETED")
print("========================================")