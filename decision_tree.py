# ============================================================
#  PRODIGY INFOTECH – Data Science Internship
#  Task 03: Decision Tree Classifier – Bank Marketing Dataset
#  Author : Abdul Saif
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, auc)
from sklearn.preprocessing import LabelEncoder
from ucimlrepo import fetch_ucirepo

# ── Style ────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 120, "figure.autolayout": True})

# ============================================================
# 1.  LOAD DATA
# ============================================================
print("=" * 55)
print("  BANK MARKETING – DECISION TREE CLASSIFIER")
print("=" * 55)

# Fetch directly from UCI ML Repository
bank = fetch_ucirepo(id=222)
X_raw = bank.data.features.copy()
y_raw = bank.data.targets.copy()

df = X_raw.copy()
df["y"] = y_raw.values.ravel()   # target: 'yes' / 'no'

print(f"\n── Shape: {df.shape}")
print(f"── Columns: {list(df.columns)}")
print(f"\n── Target distribution:\n{df['y'].value_counts()}")
print(f"\n── First 5 rows:\n{df.head()}")

# ============================================================
# 2.  DATA CLEANING & PREPROCESSING
# ============================================================
print("\n\n── Missing / unknown values per column:")
for col in df.columns:
    n = (df[col] == "unknown").sum()
    if n > 0:
        print(f"   {col}: {n} unknowns")

# Replace 'unknown' with NaN then fill with mode
df.replace("unknown", np.nan, inplace=True)
for col in df.select_dtypes(include="object").columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Encode target
df["y"] = (df["y"] == "yes").astype(int)   # 1 = subscribed, 0 = not

# Encode all categorical features with LabelEncoder
le = LabelEncoder()
cat_cols = df.select_dtypes(include="object").columns.tolist()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

print("\n── After encoding, dtypes:\n", df.dtypes)
print("\n── Class balance (0=No, 1=Yes):\n", df["y"].value_counts())

# ============================================================
# 3.  FEATURE / TARGET SPLIT & TRAIN-TEST SPLIT
# ============================================================
X = df.drop("y", axis=1)
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n── Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ============================================================
# 4.  TRAIN DECISION TREE
# ============================================================
dt = DecisionTreeClassifier(
    max_depth=5,          # keep it interpretable
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced",   # handles class imbalance
    random_state=42
)
dt.fit(X_train, y_train)
print("\n── Model trained successfully!")

# Cross-validation
cv_scores = cross_val_score(dt, X, y, cv=5, scoring="accuracy")
print(f"\n── 5-Fold CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# ============================================================
# 5.  EVALUATION
# ============================================================
y_pred = dt.predict(X_test)
y_prob = dt.predict_proba(X_test)[:, 1]

print("\n" + "=" * 55)
print("  CLASSIFICATION REPORT")
print("=" * 55)
print(classification_report(y_test, y_pred,
                             target_names=["No (0)", "Yes (1)"]))

# ============================================================
# 6.  VISUALISATIONS
# ============================================================

# ── Fig 1 · Decision Tree (top 3 levels) ────────────────────
fig1, ax = plt.subplots(figsize=(20, 8))
plot_tree(dt, max_depth=3, feature_names=X.columns.tolist(),
          class_names=["No", "Yes"], filled=True,
          rounded=True, fontsize=9, ax=ax)
ax.set_title("Decision Tree Classifier (Top 3 Levels)",
             fontsize=14, fontweight="bold")
plt.savefig("fig1_decision_tree.png", bbox_inches="tight")
plt.show()
print("✔  Saved fig1_decision_tree.png")

# ── Fig 2 · Confusion Matrix ─────────────────────────────────
fig2, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
plt.savefig("fig2_confusion_matrix.png", bbox_inches="tight")
plt.show()
print("✔  Saved fig2_confusion_matrix.png")

# ── Fig 3 · ROC Curve ────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
fig3, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr, tpr, color="#2ecc71", lw=2,
        label=f"ROC Curve (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve", fontsize=13, fontweight="bold")
ax.legend(loc="lower right")
plt.savefig("fig3_roc_curve.png", bbox_inches="tight")
plt.show()
print("✔  Saved fig3_roc_curve.png")

# ── Fig 4 · Feature Importance ───────────────────────────────
importances = pd.Series(dt.feature_importances_,
                         index=X.columns).sort_values(ascending=False)
top10 = importances.head(10)
fig4, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(top10.index[::-1], top10.values[::-1],
               color=sns.color_palette("muted", 10)[::-1])
ax.set_title("Top 10 Feature Importances", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
for bar, val in zip(bars, top10.values[::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
plt.savefig("fig4_feature_importance.png", bbox_inches="tight")
plt.show()
print("✔  Saved fig4_feature_importance.png")

# ── Fig 5 · Subscription Rate by Key Features ───────────────
fig5, axes = plt.subplots(1, 3, figsize=(14, 5))
fig5.suptitle("Subscription Rate by Key Demographics",
              fontsize=13, fontweight="bold")

# Re-load original (non-encoded) for readable labels
bank2 = fetch_ucirepo(id=222)
df2 = bank2.data.features.copy()
df2["y"] = (bank2.data.targets.values.ravel() == "yes").astype(int)
df2.replace("unknown", np.nan, inplace=True)
for col in df2.select_dtypes(include="object").columns:
    df2[col].fillna(df2[col].mode()[0], inplace=True)

for ax, col, title in zip(axes,
                           ["job", "marital", "education"],
                           ["Subscription Rate by Job",
                            "Subscription Rate by Marital Status",
                            "Subscription Rate by Education"]):
    sr = df2.groupby(col)["y"].mean().sort_values(ascending=False)
    ax.bar(sr.index, sr.values,
           color=sns.color_palette("muted", len(sr)))
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("Subscription Rate")
    ax.set_xticklabels(sr.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 0.6)

plt.savefig("fig5_subscription_rates.png", bbox_inches="tight")
plt.show()
print("✔  Saved fig5_subscription_rates.png")

# ============================================================
# 7.  KEY INSIGHTS
# ============================================================
print("\n" + "=" * 55)
print("  KEY INSIGHTS")
print("=" * 55)
print(f"\n• Model Accuracy          : {(y_pred == y_test).mean():.1%}")
print(f"• ROC-AUC Score           : {roc_auc:.3f}")
print(f"• 5-Fold CV Accuracy      : {cv_scores.mean():.1%}")
print(f"\n• Top 3 Predictive Features:")
for feat, imp in importances.head(3).items():
    print(f"   - {feat}: {imp:.4f}")

print("\n── Analysis complete. All figures saved as PNG files.")
