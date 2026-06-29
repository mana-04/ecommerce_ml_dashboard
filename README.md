# 🛒 E-Commerce Customer Churn Prediction & Customer Segmentation

A machine learning project that analyzes customer purchasing behavior to **predict customer churn** and **segment customers into meaningful groups** using RFM analysis and unsupervised learning techniques.

---

## 📌 Project Overview

Customer retention is significantly cheaper than customer acquisition. This project helps businesses identify:

* Customers who are likely to churn.
* High-value and loyal customers.
* Customer segments requiring different retention strategies.

The project combines:

1. **Customer Churn Prediction (Supervised Learning)**
2. **Customer Segmentation (Unsupervised Learning)**

using real-world e-commerce transaction data.

---

## 🎯 Objectives

* Predict whether a customer will churn.
* Segment customers based on purchasing behavior.
* Compare multiple machine learning algorithms.
* Prevent data leakage using a temporal split strategy.
* Generate actionable business insights for customer retention.

---

## 📂 Dataset

**Dataset:** Online Retail Transaction Dataset

The dataset contains:

* Customer IDs
* Invoice information
* Product information
* Purchase quantities
* Prices
* Countries
* Transaction dates

Each row represents a product purchased in a transaction.

---

## 🧹 Data Preprocessing

### Data Cleaning

* Removed missing Customer IDs.
* Removed cancelled invoices.
* Removed invalid transactions (negative quantities/prices).
* Removed duplicate records.

### Outlier Treatment

* Capped extreme values at the **99th percentile** instead of deleting them to preserve legitimate wholesale customer behavior.

---

## ⏳ Temporal Split (Leakage Prevention)

The project uses two time windows:

### Observation Window

Used to create customer features:

* Recency
* Frequency
* Monetary Value
* Tenure
* Average Order Value
* Purchase Regularity

### Outcome Window

Used to determine whether customers purchased again or churned.

This approach prevents **data leakage** by ensuring future information is never used when creating features.

---

## ⚙️ Feature Engineering

The following customer-level features were created:

| Feature               | Description                         |
| --------------------- | ----------------------------------- |
| Recency               | Days since last purchase            |
| Frequency             | Number of unique purchases          |
| Monetary              | Total customer spending             |
| Distinct Products     | Number of unique products purchased |
| Tenure                | Customer lifetime in days           |
| Average Order Value   | Average spending per order          |
| Purchase Interval Std | Purchase regularity                 |
| Is_UK                 | Country indicator                   |

---

# 🤖 Customer Churn Prediction

## Models Implemented

* Logistic Regression
* k-Nearest Neighbors (k-NN)
* Support Vector Machine (SVM)
* Random Forest
* XGBoost

---

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC

Cross-validation was performed using:

```python
StratifiedKFold(n_splits=5)
```

---

## Hyperparameter Tuning

The project explores:

* Regularization trade-offs (L1 vs L2)
* Bias-Variance trade-off
* Model optimization using cross-validation.

---

# 👥 Customer Segmentation

Customer segmentation was performed using **RFM analysis**.

## Clustering Algorithms

* K-Means
* Gaussian Mixture Model (GMM)
* Hierarchical Clustering
* DBSCAN

---

## Cluster Evaluation Metrics

* Silhouette Score
* Davies-Bouldin Index

---

## Why k = 4?

Although k=2 produced the highest silhouette score, it only separated customers into:

* Active customers
* Inactive customers

which duplicated the churn prediction problem.

Therefore, **k = 4** was selected because it produced more business-actionable customer segments.

---

## Customer Segments

Examples of discovered segments:

* 🏆 VIP Customers
* ❤️ Loyal Customers
* ⚠️ At-Risk Customers
* 💤 Low-Value Customers

---

# 📊 Visualizations

The project includes:

* Feature Distributions
* Correlation Heatmap
* Churn Class Distribution
* ROC Curves
* Precision-Recall Curves
* Feature Importance Plots
* Elbow Method
* Silhouette Analysis
* Dendrogram
* PCA Cluster Visualization
* Cluster Profiles

---

# 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* Matplotlib
* Seaborn
* SciPy


---

# 📈 Business Impact

This project enables businesses to:

✅ Identify customers at risk of churn.

✅ Prioritize retention efforts.

✅ Understand customer purchasing behavior.

✅ Design targeted marketing campaigns.

✅ Improve customer lifetime value and retention.

---

# 🔮 Future Improvements

* Deploy as an interactive dashboard.
* Incorporate Customer Lifetime Value (CLV) prediction.
* Include deep learning approaches.
* Add real-time churn monitoring.
* Use return transactions to calculate net spending behavior.


---

> **"Understanding customer behavior is not just about predicting who will leave—it's about knowing whom to retain and how to engage them effectively."**


