 Credit Risk Scoring System

## 📌 Project Overview

This project implements a **Credit Risk Scoring System** using Python and machine learning. 
The goal is to predict whether a customer poses a credit risk (“good” or “bad”) based on personal and financial features.

The system includes:

* Data preprocessing pipeline for handling missing values, categorical encoding, and feature scaling.
* Feature engineering for improved model performance.
* Logistic Regression classifier for credit risk prediction.
* Model saving and loading with `joblib` for easy deployment.


## 🗂 Project Structure


Credit-Risk-Scoring-System/
│
├── data/
│     └──raw/                  # Original dataset
│          └── german_credit_data.csv
│
├── model/
│   └── credit_risk_pipeline.pkl  # Trained ML pipeline
│
├── src/
│   ├── main.py               # Main script: preprocessing, training, evaluation
│  
│
└── README.md


## ⚡ Features

* Handles both **numerical and categorical features**.
* Missing categorical values are replaced with `"Unknown"`.
* Scales numeric features for improved model performance.
* Generates additional **feature engineered columns**, such as `Real credit = Age * Credit amount`.
* Preprocessing and model combined in a **Pipeline**, enabling consistent transformations for new data.

-
## 🛠 Technologies Used

* Python 3.x
* pandas, numpy
* scikit-learn
* matplotlib, seaborn
* joblib

---

## 🚀 How to Run

1. Clone the repository:

```bash
git clone <your-repo-link>
```

2. Navigate to the project folder:

```bash
cd Credit-Risk-Scoring-System/src
```

3. Install required packages:

```bash
pip install -r requirements.txt
```

4. Run the main script:

```bash
python main.py
```

5. The trained model will be saved in the `model/` folder as `credit_risk_pipeline.pkl`.

---

## 📊 Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

Example results from the test set:

```
Accuracy: 0.74
Precision: 0.78
Recall: 0.87
F1-score: 0.82
```

---

## 📝 Next Steps / Future Work

* Experiment with more advanced models (Random Forest, XGBoost).
* Hyperparameter tuning for better performance.
* Create a **web app or API** for real-time predictions.
* Add more datasets to improve generalization.

---

## 📂 References

* [German Credit Dataset - UCI](https://archive.ics.uci.edu/ml/datasets/statlog+%28german+credit+data%29)
* [Scikit-learn Documentation](https://scikit-learn.org/stable/)


