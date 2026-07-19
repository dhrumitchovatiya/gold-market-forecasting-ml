# Gold Market Forecasting | Aurum Regime Continuum

## Project Overview

This project investigates whether short-term gold price movement can be predicted using technical price action, machine learning, deep learning, and macroeconomic indicators.

Instead of focusing only on maximizing prediction accuracy, the project compares multiple forecasting approaches to understand the strengths and limitations of different models in predicting a highly non-stationary financial asset such as gold.

The repository demonstrates the complete evolution of the project from rule-based systems to deep learning models.

---

# Project Evolution

## Version 1 — Rule-Based Trading System

A handcrafted trading strategy using technical price action.

### Techniques

- ATR Expansion
- Range Expansion
- Trend Filters
- Market Regime Classification

### Result

**Accuracy:** **35.09%**

### Key Finding

Rule-based systems struggled to adapt to changing market conditions.

---

## Version 2 — XGBoost Machine Learning

Traditional machine learning using engineered technical indicators.

### Models

- Baseline XGBoost
- Wick-Enhanced XGBoost

### Features

- ATR14
- Range Percentage
- Signed Body
- Body Ratio
- WMA Slope Difference
- Upper Wick Ratio
- Lower Wick Ratio
- Lag1
- Lag2
- Lag3

### Results

| Model | Accuracy |
|--------|----------|
| Baseline XGBoost | **31.64%** |
| Wick-Enhanced XGBoost | **38.63%** |

### Key Finding

Adding wick rejection patterns and lag features improved prediction accuracy over the baseline model.

---

## Version 3 — Feed Forward Neural Network

A fully connected neural network trained using technical indicators.

### Features

- Technical indicators
- Feature scaling
- Dropout regularization

### Result

**Accuracy:** **37.48%**

### Key Finding

The neural network successfully learned nonlinear relationships from technical indicators but did not outperform the best XGBoost model.

---

## Version 4 — LSTM with Technical + Macroeconomic Variables

A sequence-based deep learning model combining technical indicators with macroeconomic variables.

### Additional Features

- US 10-Year Treasury Yield
- Consumer Price Index (CPI)
- Federal Funds Rate
- Bond Momentum
- Bond Volatility
- Gold/Bond Ratio
- Gold/CPI Ratio
- Gold/Fed Ratio
- Real Rate Proxy

### Methodology

- Rolling Window Validation (2016–2025)
- Time-Series Sequence Learning
- Time-Decay Sample Weighting

### Result

**Average Rolling Accuracy:** **34.94%**

**Best Rolling Window Accuracy:** **45.66% (2024)**

### Key Finding

Adding macroeconomic variables created a more comprehensive forecasting framework, but short-term gold prediction remained challenging due to the dynamic and non-stationary nature of financial markets.

---

# Dataset

## Gold Price Data

- Daily OHLC data
- Period: **2010–2025**

## Macroeconomic Variables

- US 10-Year Treasury Yield
- Consumer Price Index (CPI)
- Federal Funds Rate

---

# Data Preparation

- Removed corrupted market records
- Filtered data from 2010 onward
- Merged macroeconomic datasets
- Forward-filled missing macroeconomic values
- Engineered technical and macroeconomic features
- Standardized model inputs

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Matplotlib

---

# Repository Structure

```
gold-market-forecasting/
│
├── data/
│   ├── gold_prices.csv
│   ├── 10 year bond.csv
│   ├── CPIAUCSL.csv
│   └── FEDFUNDS.csv
│
├── models/
│   ├── gold_rule_based.py
│   ├── gold_xgboost.py
│   ├── gold_neural_network.py
│   └── gold_macro_neural_network.py
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# Key Takeaways

- Pure OHLC data contains limited predictive information for short-term gold direction.
- Wick rejection patterns improve machine learning performance.
- Deep learning provides an alternative modeling approach but does not automatically outperform tree-based methods.
- Macroeconomic variables add valuable market context, although predicting gold remains inherently difficult because market behavior changes across economic regimes.

---

# Future Improvements

- Transformer-based time-series forecasting
- Attention mechanisms
- Additional macroeconomic indicators
- Explainable AI (SHAP)
- Probabilistic forecasting

---

## Author

**Dhrumit Chovatiya**

M.Sc. Organic Chemistry | Data Science | Machine Learning | Cheminformatics