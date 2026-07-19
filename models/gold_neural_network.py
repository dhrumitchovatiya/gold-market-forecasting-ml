import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

DATA_PATH = "gold_prices.csv"
START_DATE = "2010-01-01"

def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.lower() for c in df.columns]

    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print("\n====================================")
    print("DATA CLEANING")
    print("====================================")

    print("Original Rows:", len(df))

    df = df[df["date"] >= START_DATE].copy()

    print("Rows After 2010 Filter:", len(df))

    bad_rows = (
        (df["open"] == df["high"]) &
        (df["high"] == df["low"]) &
        (df["low"] == df["close"])
    )

    print("Bad Rows Removed:", bad_rows.sum())

    df = df[~bad_rows].copy()
    df = df.reset_index(drop=True)

    print("Final Clean Rows:", len(df))

    return df

def WMA(series, period):
    weights = np.arange(1, period + 1)
    return series.rolling(period).apply(
        lambda prices: np.dot(prices, weights) / weights.sum(),
        raw=True
    )

def create_features(df):
    df = df.copy()

    df["range_size"] = df["high"] - df["low"]
    df["range_size"] = df["range_size"].replace(0, np.nan)

    df["range_percent"] = (df["range_size"] / df["close"]) * 100

    df["signed_body"] = df["close"] - df["open"]
    df["signed_body_ratio"] = df["signed_body"] / df["range_size"]

    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]

    df["upper_wick_ratio"] = df["upper_wick"] / df["range_size"]
    df["lower_wick_ratio"] = df["lower_wick"] / df["range_size"]

    df["daily_return"] = (
        (df["close"] - df["close"].shift(1)) /
        df["close"].shift(1)
    ) * 100

    df["lag1"] = df["daily_return"].shift(1)
    df["lag2"] = df["daily_return"].shift(2)
    df["lag3"] = df["daily_return"].shift(3)

    df["atr14"] = df["range_size"].rolling(14).mean()

    df["wma20"] = WMA(df["close"], 20)
    df["wma50"] = WMA(df["close"], 50)

    df["wma20_slope"] = df["wma20"] - df["wma20"].shift(1)
    df["wma50_slope"] = df["wma50"] - df["wma50"].shift(1)

    df["slope_difference"] = (
        df["wma20_slope"] - df["wma50_slope"]
    )

    return df

def create_labels(df):
    df = df.copy()

    df["future_return_3d"] = (
        (df["close"].shift(-3) - df["close"]) /
        df["close"]
    ) * 100

    conditions = [
        df["future_return_3d"] <= -0.69,
        ((df["future_return_3d"] > -0.69) &
         (df["future_return_3d"] < 0.69)),
        df["future_return_3d"] >= 0.69
    ]

    labels = [0, 1, 2]

    df["target"] = np.select(
        conditions,
        labels,
        default=1
    )

    return df

def main():
    df = load_data()
    df = create_features(df)
    df = create_labels(df)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)

    features = [
        "atr14",
        "range_percent",
        "signed_body",
        "signed_body_ratio",
        "lag1",
        "lag2",
        "lag3",
        "upper_wick_ratio",
        "lower_wick_ratio",
        "slope_difference"
    ]

    X = df[features]
    y = df["target"]

    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    y_train_cat = to_categorical(y_train, num_classes=3)

    model = Sequential([
        Dense(64, activation="relu", input_shape=(len(features),)),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(3, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        X_train,
        y_train_cat,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )

    pred_probs = model.predict(X_test)
    y_pred = np.argmax(pred_probs, axis=1)

    print("\n====================================")
    print("NEURAL NETWORK RESULTS")
    print("====================================\n")

    print(classification_report(y_test, y_pred))

    print("\nCONFUSION MATRIX\n")
    print(confusion_matrix(y_test, y_pred))

    accuracy = ((y_pred == y_test).mean()) * 100

    print("\n====================================")
    print("FINAL ACCURACY")
    print("====================================\n")
    print(f"Overall Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    main()
