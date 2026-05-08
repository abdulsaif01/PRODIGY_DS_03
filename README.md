# PRODIGY_DS_03 – Decision Tree Classifier

> **Prodigy InfoTech – Data Science Internship | Task 03**

## 📌 Task Description
Build a Decision Tree Classifier to predict whether a customer will subscribe to a term deposit, based on their demographic and behavioral data from the Bank Marketing dataset (UCI ML Repository).

---

## 📂 Repository Structure
```
PRODIGY_DS_03/
│
├── decision_tree.py            # Main classifier script
├── fig1_decision_tree.png      # Decision tree diagram
├── fig2_confusion_matrix.png   # Confusion matrix
├── fig3_roc_curve.png          # ROC curve with AUC
├── fig4_feature_importance.png # Top 10 feature importances
├── fig5_subscription_rates.png # Subscription rates by demographics
└── README.md
```

---

## 📊 Dataset
- **Source:** [UCI ML Repository – Bank Marketing Dataset (ID: 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Records:** 45,211 rows | 16 features
- **Target:** Whether the client subscribed to a term deposit (`yes` / `no`)

---

## 🔧 Libraries Used
- `pandas` & `numpy` – data manipulation
- `matplotlib` & `seaborn` – visualizations
- `scikit-learn` – model building & evaluation
- `ucimlrepo` – direct dataset loading from UCI

---

## 🧹 Preprocessing Steps
- Replaced `unknown` values with column mode
- Label encoded all categorical features
- Applied `class_weight="balanced"` to handle class imbalance
- Stratified 80/20 train-test split

---

## 🌳 Model – Decision Tree Classifier
| Parameter | Value |
|---|---|
| max_depth | 5 |
| min_samples_split | 20 |
| min_samples_leaf | 10 |
| class_weight | balanced |
| random_state | 42 |

---

## 📈 Visualizations
| Figure | Description |
|--------|-------------|
| Fig 1 | Decision Tree diagram (top 3 levels) |
| Fig 2 | Confusion Matrix |
| Fig 3 | ROC Curve with AUC Score |
| Fig 4 | Top 10 Feature Importances |
| Fig 5 | Subscription rates by job, marital status & education |

---

## 💡 Key Insights
- **Duration** of last contact is the most predictive feature
- **Job type** and **age** are also strong predictors
- Customers contacted in **March, September & October** had higher subscription rates
- Clients with **no previous contact** were less likely to subscribe
- Model achieved strong **ROC-AUC score**, indicating good discriminative ability

---

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn ucimlrepo
python decision_tree.py
```

---

## 🔗 Connect
**Intern:** Abdul Saif
**Internship:** Prodigy InfoTech – Data Science Track
**Track Code:** DS | **Task:** 03

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com)
