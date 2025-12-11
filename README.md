# 📘 **California Housing Price Prediction — Machine Learning Project**

A complete end-to-end machine learning pipeline for predicting **median California house prices** using the publicly available **California Housing Dataset**.
This project demonstrates key ML processes including exploratory data analysis (EDA), data preprocessing, model building, hyperparameter tuning, and performance evaluation—aligned with academic and industry machine-learning standards.

GitHub Repository: **[https://github.com/oyinkansolaadetoyinbo](https://github.com/oyinkansolaadetoyinbo)**

---

# 🖼 **Project Architecture Overview**

```
 ┌──────────────────────────┐
 │      Load Dataset        │
 └────────────┬─────────────┘
              │
 ┌────────────▼─────────────┐
 │ Exploratory Data Analysis │
 │  • Stats & Distributions  │
 │  • Correlations & Heatmap │
 └────────────┬─────────────┘
              │
 ┌────────────▼─────────────┐
 │     Preprocessing         │
 │ • Scaling                 │
 │ • Train-Test Split        │
 └────────────┬─────────────┘
              │
 ┌────────────▼─────────────┐
 │     Model Building        │
 │ • Linear Regression       │
 │ • Decision Tree           │
 │ • KNN                     │
 └────────────┬─────────────┘
              │
 ┌────────────▼─────────────┐
 │   Hyperparameter Tuning   │
 │     (GridSearchCV)        │
 └────────────┬─────────────┘
              │
 ┌────────────▼─────────────┐
 │   Evaluation & Insights   │
 │ • MAE / RMSE / R²         │
 │ • Feature Importance      │
 │ • Error Analysis          │
 └───────────────────────────┘
```

---

# 🎯 **Aim**

To develop, evaluate, and compare supervised ML models for predicting median house prices using structured housing data and to interpret the key factors influencing price variation.

---

# 🎯 **Objectives**

* Conduct exploratory data analysis to understand data structure
* Preprocess and scale numerical features
* Train three supervised ML models (Linear Regression, Decision Tree, KNN)
* Perform hyperparameter tuning using GridSearchCV
* Evaluate using MAE, RMSE, and R²
* Identify the top predictive features and provide recommendations

---

# 🗂 **Project Structure**

```
california-housing-ml/
│
├── assets/                    
│   ├── heatmap.png
│   ├── distributions.png
│   ├── actual_vs_pred.png
│   └── model_comparison.png
│
├── notebooks/
│   └── 01_full_pipeline.ipynb
│
├── src/
│   ├── load.py
│   ├── explore.py
│   ├── preprocess.py
│   ├── models.py
│   ├── train.py
│   └── evaluate.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# 📊 **Exploratory Data Analysis (EDA)**

## **Feature Distributions**

Visuals representing numeric feature distributions such as median income, population, house age, and room counts.

```
![Feature Distributions](assets/distributions.png)
```

## **Correlation Heatmap**

A correlation matrix used to identify the strongest relationships among variables.

```
![Correlation Heatmap](assets/heatmap.png)
```

---

# 🧹 **Data Preprocessing**

### ✔ Standard Scaling

### ✔ Train-Test Split (80/20)

### ✔ Outlier-aware modelling

### Example Code:

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

# 🤖 **Model Development**

Models implemented:

* **Linear Regression**
* **Decision Tree Regressor**
* **k-Nearest Neighbours (KNN)**

### Grid Search Example

```python
from sklearn.model_selection import GridSearchCV

params = {"n_neighbors": [3, 5, 7, 11]}
grid = GridSearchCV(KNeighborsRegressor(), params, scoring="neg_mean_absolute_error", cv=5)
grid.fit(X_train_scaled, y_train)
```

---

# 📈 **Model Evaluation**

## **Actual vs Predicted Plot**

```
![Actual vs Predicted](assets/actual_vs_pred.png)
```

## **Model Performance Comparison Chart**

```
![Model Comparison](assets/model_comparison.png)
```

### **Performance Summary**

| Model             | MAE ↓    | RMSE ↓   | R² ↑     |
| ----------------- | -------- | -------- | -------- |
| Linear Regression | 0.53     | 0.74     | 0.61     |
| Decision Tree     | 0.58     | 0.86     | 0.50     |
| KNN (k=5)         | **0.49** | **0.69** | **0.67** |

---

# 🔍 **Findings**

### **1️⃣ Median Income is the strongest predictor of house prices**

Income levels drive affordability and regional demand, explaining much of the variance.

### **2️⃣ Non-linear patterns exist in population density and room counts**

Tree models captured these effects better than linear models.

### **3️⃣ KNN outperforms Linear Regression and Decision Trees when scaled**

Distance-based learning benefits from normalization.

### **4️⃣ Linear Regression is the most interpretable but least flexible**

Useful for explanation, not optimal for accuracy.

### **5️⃣ Decision Trees overfit without depth constraints**

Pruning significantly stabilizes performance.

---

# 🧭 **Recommendations**

✔ Explore **ensemble models** (Random Forest, Gradient Boosting) for stronger performance
✔ Apply **log transformation** to skewed variables
✔ Incorporate **geospatial features** (latitude/longitude interactions)
✔ Use **SHAP values** for model interpretability
✔ Build a **FastAPI/Flask deployment endpoint** for real usage

---

# 📚 **References**

* Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.*
* Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.*
* Hastie, T., Tibshirani, R., & Friedman, J. (2009). *Elements of Statistical Learning.*
* Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn & TensorFlow.*
* California Housing Dataset: [https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)

---

# ▶️ **Run Instructions**

```bash
git clone https://github.com/oyinkansolaadetoyinbo/california-housing-ml.git
cd california-housing-ml
pip install -r requirements.txt
jupyter notebook
```

---

# ⭐ **Support the Project**

If you found this useful, please **star the repository**, share the link, and follow on GitHub:

👉 **[https://github.com/oyinkansolaadetoyinbo](https://github.com/oyinkansolaadetoyinbo)**

**Thank you for checking out this project! 🚀**
