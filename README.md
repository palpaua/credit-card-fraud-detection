# credit-card-fraud-detection
Uses anonymized credit card transaction data to classify transactions as fraudulent or genuine
# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using classification models, with a focus on handling severe class imbalance — a common real-world challenge in fraud detection.

## Problem Statement

Credit card fraud causes significant financial losses for banks and customers every year. Detecting fraud is difficult because fraudulent transactions are extremely rare compared to genuine ones, making it a highly imbalanced classification problem. This project builds and compares multiple machine learning models to classify transactions as fraudulent or genuine, and evaluates them using metrics suited to imbalanced data rather than plain accuracy.

## Dataset

- **Source:** [Credit Card Fraud Detection — Kaggle (mlg-ulb)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 31 columns
- **Features:** `Time`, `V1`–`V28` (PCA-transformed, anonymised for confidentiality), `Amount`
- **Target:** `Class` (0 = genuine, 1 = fraud)
- **Class distribution:** ~99.83% genuine, ~0.17% fraud — highly imbalanced

## Approach

1. **Exploratory Data Analysis (EDA)** — examined class distribution, feature correlations, and the relationship between `Amount`, `Time`, and fraud.
2. **Data Cleaning** — checked and handled missing values.
3. **Feature Scaling** — applied `StandardScaler` to `Amount` and `Time` (V1–V28 were already PCA-scaled).
4. **Train-Test Split** — used a stratified 80/20 split to preserve the real-world class ratio in the test set.
5. **Class Imbalance Handling** — applied **SMOTE** (Synthetic Minority Oversampling Technique) on the training set only, to give models enough fraud examples to learn from, without distorting the test set's real-world distribution.
6. **Model Training** — trained and compared three classifiers:
   - Logistic Regression
   - Decision Tree
   - K-Nearest Neighbors (KNN)
7. **Evaluation** — used Precision, Recall, F1-score, ROC-AUC, and confusion matrices instead of accuracy alone, since accuracy is misleading on imbalanced data.

## Results

| Model                | Precision | Recall | F1-score | ROC-AUC |
|-----------------------|-----------|--------|----------|---------|
| Logistic Regression   | 0.06      | 0.92   | 0.11     | 0.946   |
| Decision Tree          | 0.04      | 0.88   | 0.08     | 0.921   |
| K-Nearest Neighbours    | 0.46      | 0.88   | 0.61     | 0.938   |

*(Precision, Recall, and F1-score above are for the fraud class (Class 1), since that's the class of interest in this problem)*

## Key Insight

All three models achieved high recall on the fraud class (88–92%), meaning they successfully caught most actual fraud cases. However, precision varied significantly:

- **Logistic Regression** and **Decision Tree** had very low precision (0.06 and 0.04) despite high recall — they flagged a large number of genuine transactions as fraud (high false positives), which would be costly in practice due to excessive false alarms and customer friction.
- **KNN** struck the best balance, with the highest precision (0.46) and F1-score (0.61) while still maintaining strong recall (0.88) — making it the most practically useful model of the three for this dataset, since it catches most fraud while generating far fewer false alarms.
- **ROC-AUC** was highest for Logistic Regression (0.946), closely followed by KNN (0.938), indicating both models separate the two classes well across thresholds — but ROC-AUC alone doesn't capture the precision-recall tradeoff that matters most here, which is why KNN's F1-score makes it the stronger overall choice.

This highlights why accuracy alone would have been a poor metric here — a naive model predicting "genuine" for everything would score ~99.8% accuracy while catching zero fraud.

## Tech Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)

# Limitations

- Features `V1`–`V28` are PCA-transformed for confidentiality, so individual feature importance cannot be interpreted in real-world business terms.
- The dataset represents transactions from European cardholders over a two-day period in 2013, so patterns may not generalize to all fraud types or time periods.

# Future Improvements

- Experiment with ensemble methods (Random Forest, XGBoost) for potentially better performance.
- Try both SMOTE and undersampling and compare their effect on model performance.
- Explore threshold tuning to optimize the precision-recall tradeoff for a specific business cost model.
- Build a simple interface (e.g., Streamlit) to demo real-time predictions.

# How to Run

This project was built and run on **Google Colab**.

1. Open `credit_card_fraud_detection.py` in Google Colab (or upload it to your own Colab environment).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Upload the dataset (`creditcard.csv`) to your Colab session.
4. Run all cells in order.

# Author

Pal Paua 
https://www.linkedin.com/in/pal-paua-095628330?utm_source=share_via&utm_content=profile&utm_medium=member_ios
