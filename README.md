# 🌫️ AQI Prediction using Machine Learning

## 📌 Overview

This project predicts Air Quality Index (AQI) using a comprehensive machine learning pipeline that includes:

* 📈 Regression → Predict exact AQI values
* 🏷️ Classification → Predict AQI categories
* 🔍 Clustering → Discover different pollution patterns

The model leverages time-series data along with advanced feature engineering to improve prediction accuracy.

---

## 🌟 What Makes This Project Unique?

Unlike traditional AQI prediction models that rely only on meteorological and pollutant data, this project incorporates **real-world external factors** that significantly impact air quality.

### 🔍 Key Differentiators

* 🔥 **Stubble Burning / Fire Activity Integration**
  Includes `fire_count` as a feature to capture the impact of agricultural burning on pollution levels.

* 🌦️ **Advanced Feature Engineering**

  * Lag features (previous day impact)
  * Rolling averages (7-day trends)
  * Trend-based features (day-to-day changes)

* 📊 **A/B Testing for Feature Validation**
  Demonstrates that fire-related features **improve prediction performance**, proving real-world relevance.

* 🧠 **Multi-Model Approach**

  * Regression models (Linear, Decision Tree, Random Forest, SVR, KNN)
  * Classification models (SVC, Naive Bayes, Random Forest, etc.)
  * Clustering using K-Means

### 🚀 Real-World Relevance

This approach makes the model more realistic and applicable, especially in regions where **seasonal stubble burning and environmental conditions** significantly influence AQI.

---

## ⚙️ Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn

---

## 📊 Models Used

### Regression

* Linear Regression
* Decision Tree Regressor
* Support Vector Regressor (SVR)
* K-Nearest Neighbors
* Random Forest Regressor

### Classification

* Naive Bayes
* Decision Tree Classifier
* Support Vector Classifier (SVC)
* K-Nearest Neighbors
* Random Forest Classifier

### Clustering

* K-Means Clustering

---

## 🧪 Key Features

* ⏱️ TimeSeriesSplit cross-validation
* 🧠 Extensive feature engineering (lags, rolling, trends)
* 🔬 A/B testing to validate feature importance
* 📉 Feature importance analysis
* 📊 Visualization of clustering and predictions

---

## 📁 Dataset

The dataset used in this project is included as:

```
finally_dataset.csv
```

* Contains pollutant, meteorological, and fire-related data
* Covers time period from **2021 to 2024**

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/aqi-prediction-ml.git
cd aqi-prediction-ml
```

### 2. Create virtual environment (optional but recommended)

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

```bash
python aqi.py
```

---

## 📈 Results

* ✅ Best Regression Model: Random Forest (Tuned)

* 📉 RMSE: ~52

* 📊 R² Score: ~0.56

* ✅ Best Classification Model: Random Forest (Tuned)

* 🎯 Accuracy: ~66%

---

## 🔮 Future Improvements

* Hyperparameter tuning using GridSearchCV
* Deploy as a web app (Streamlit/Flask)
* Incorporate real-time AQI data APIs
* Improve handling of class imbalance

---

## 👨‍💻 Author

Shray Mathur
