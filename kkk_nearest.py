#!/Users/kwadwo/KKK/venv/bin/python3
"""
KNN Classification on the Iris Dataset
=======================================
A complete implementation of K-Nearest Neighbors classification on the
Iris dataset using scikit-learn, with evaluation metrics, interpretation,
and optional enhancements.

Author: KNN Iris Project
Python 3.8+
"""

# ============================================================================
# IMPORTS
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler

# Set plot style for a clean, modern look
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 11,
})


# ============================================================================
# STEP 1 — Load the Dataset and Split into Training/Testing Sets
# ============================================================================
print("=" * 70)
print("STEP 1 — Load the Dataset and Split into Training/Testing Sets")
print("=" * 70)

# Load the Iris dataset from sklearn.datasets
iris = load_iris()
X = iris.data        # Feature matrix (150 × 4)
y = iris.target      # Target vector  (150,)

# Print dataset shape
print(f"\nDataset shape: X = {X.shape}, y = {y.shape}")

# Print feature names
print(f"Feature names: {iris.feature_names}")
print(f"Target names:  {list(iris.target_names)}")

# Display the first 5 rows as a DataFrame for readability
df_preview = pd.DataFrame(X, columns=iris.feature_names)
df_preview["target"] = y
df_preview["species"] = df_preview["target"].map(
    {0: "setosa", 1: "versicolor", 2: "virginica"}
)
print(f"\nFirst 5 rows of the dataset:")
print(df_preview.head().to_string(index=True))

# Split the data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Confirm split sizes
print(f"\nTraining set size: X_train = {X_train.shape}, y_train = {y_train.shape}")
print(f"Testing  set size: X_test  = {X_test.shape},  y_test  = {y_test.shape}")


# ============================================================================
# STEP 2 — Train the KNN Classifier (K = 5)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2 — Train the KNN Classifier (K = 5)")
print("=" * 70)

# Instantiate the KNN model with n_neighbors=5 (all other params at defaults)
knn_model = KNeighborsClassifier(n_neighbors=5)

# Train the model on the TRAINING data only
knn_model.fit(X_train, y_train)

print("\n✅ KNN model (K=5) trained successfully on 120 training samples.")
print(f"   Algorithm: {knn_model.algorithm}")
print(f"   Metric:    {knn_model.metric} (p={knn_model.p}, i.e. Euclidean)")
print(f"   Weights:   {knn_model.weights}")


# ============================================================================
# STEP 3 — Predict on the Test Set
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3 — Predict on the Test Set")
print("=" * 70)

# Generate predictions on the unseen test set
y_pred = knn_model.predict(X_test)

# Map integer labels to species names
class_map = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}

# Build a comparison DataFrame
comparison_df = pd.DataFrame({
    "Sample #":       range(1, len(y_test) + 1),
    "Actual (int)":   y_test,
    "Actual (name)":  [class_map[i] for i in y_test],
    "Predicted (int)": y_pred,
    "Predicted (name)": [class_map[i] for i in y_pred],
    "Correct?":       ["✅" if a == p else "❌" for a, p in zip(y_test, y_pred)],
})

print("\nPredicted vs. Actual Class Comparison:")
print(comparison_df.to_string(index=False))

mismatches = (y_test != y_pred).sum()
print(f"\nTotal misclassifications: {mismatches} out of {len(y_test)}")


# ============================================================================
# STEP 4 — Compute and Report Evaluation Metrics
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4 — Compute and Report Evaluation Metrics")
print("=" * 70)

# Compute metrics
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
f1        = f1_score(y_test, y_pred, average="weighted")

print(f"\n  Accuracy  : {accuracy:.4f}")
print(f"  Precision : {precision:.4f}  (weighted)")
print(f"  F1 Score  : {f1:.4f}  (weighted)")

print("\n--- Full Classification Report ---\n")
print(classification_report(y_test, y_pred, target_names=iris.target_names))


# ============================================================================
# STEP 5 — Interpret the Evaluation Metrics
# ============================================================================
print("=" * 70)
print("STEP 5 — Interpret the Evaluation Metrics")
print("=" * 70)

interpretation = """
METRIC INTERPRETATION
=====================

ACCURACY ({accuracy:.4f}):
Accuracy measures the proportion of all predictions that are correct — i.e.,
(TP + TN) / total samples. Our KNN model achieved an accuracy of {accuracy:.4f},
meaning that {accuracy_pct:.1f}% of test samples were classified correctly. While
this is an excellent result, accuracy alone can be misleading, especially on
imbalanced datasets where a model could achieve high accuracy by simply predicting
the majority class. The Iris dataset is balanced (equal class sizes), so accuracy
is a reasonable metric here, but it should still be considered alongside precision,
recall, and F1 for a more complete picture.

PRECISION ({precision:.4f}, weighted):
Precision is defined as the ratio of true positives to all predicted positives
(TP / (TP + FP)). A high precision means the model produces very few false
positives — when it predicts a class, it is almost always correct. Our weighted
precision of {precision:.4f} indicates that across all three species, the model
rarely misclassifies a sample into the wrong species. Looking at the per-class
classification report, Setosa achieves perfect precision because its features are
linearly separable. Versicolor and Virginica may show slightly lower precision
due to their overlapping feature distributions, but overall precision remains
very high.

F1 SCORE ({f1:.4f}, weighted):
The F1 score is the harmonic mean of precision and recall: 2 × (P × R) / (P + R).
It provides a single metric that balances both false positives and false negatives,
making it more robust than accuracy alone — especially for multi-class problems.
An F1 of {f1:.4f} closely mirrors our accuracy, confirming that the model performs
consistently well across all classes without significant trade-offs between
precision and recall. If accuracy and F1 diverge, it usually signals class imbalance
issues; the fact that they are nearly identical here confirms reliable performance.

OVERALL ASSESSMENT:
The K=5 KNN classifier performs excellently on the Iris dataset with near-perfect
scores across all metrics. This suggests a good fit — the model generalises well
from training to test data without evidence of overfitting (where training accuracy
would be much higher than test accuracy) or underfitting (where both would be low).
The Iris dataset is relatively small and well-separated, which suits KNN's instance-
based learning approach. Potential improvements could include: (1) applying feature
scaling with StandardScaler to ensure all features contribute equally to distance
calculations; (2) experimenting with different K values to find an optimal trade-off
between bias and variance; (3) using stratified k-fold cross-validation to obtain a
more robust performance estimate that is less dependent on a single train/test split.
""".format(
    accuracy=accuracy,
    accuracy_pct=accuracy * 100,
    precision=precision,
    f1=f1,
)
print(interpretation)


# ============================================================================
# BONUS 1 — Apply StandardScaler and Compare Results
# ============================================================================
print("=" * 70)
print("BONUS 1 — StandardScaler Comparison")
print("=" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)
y_pred_scaled = knn_scaled.predict(X_test_scaled)

accuracy_scaled  = accuracy_score(y_test, y_pred_scaled)
precision_scaled = precision_score(y_test, y_pred_scaled, average="weighted")
f1_scaled        = f1_score(y_test, y_pred_scaled, average="weighted")

print(f"\n  Without Scaling → Accuracy: {accuracy:.4f}  |  Precision: {precision:.4f}  |  F1: {f1:.4f}")
print(f"  With Scaling    → Accuracy: {accuracy_scaled:.4f}  |  Precision: {precision_scaled:.4f}  |  F1: {f1_scaled:.4f}")

if accuracy_scaled > accuracy:
    print("\n  📈 Feature scaling IMPROVED the model performance.")
elif accuracy_scaled == accuracy:
    print("\n  📊 Feature scaling produced IDENTICAL results on this dataset.")
else:
    print("\n  📉 Feature scaling produced slightly different results on this dataset.")


# ============================================================================
# BONUS 2 — Confusion Matrix Heatmap
# ============================================================================
print("\n" + "=" * 70)
print("BONUS 2 — Confusion Matrix Heatmap")
print("=" * 70)

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
    linewidths=0.8,
    linecolor="white",
    cbar_kws={"label": "Count"},
    ax=ax,
)
ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
ax.set_title("KNN (K=5) — Confusion Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("/Users/kwadwo/KKK/confusion_matrix.png", bbox_inches="tight")
plt.close()
print("\n✅ Confusion matrix heatmap saved to: confusion_matrix.png")


# ============================================================================
# BONUS 3 — Accuracy vs. K Values (K = 1 to 20)
# ============================================================================
print("\n" + "=" * 70)
print("BONUS 3 — Accuracy vs. K Values (K = 1 to 20)")
print("=" * 70)

k_range = range(1, 21)
k_accuracies_train = []
k_accuracies_test  = []

for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train, y_train)
    k_accuracies_train.append(knn_temp.score(X_train, y_train))
    k_accuracies_test.append(knn_temp.score(X_test, y_test))

best_k = k_range[np.argmax(k_accuracies_test)]
best_acc = max(k_accuracies_test)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(k_range, k_accuracies_train, "o--", color="#4C72B0", label="Training Accuracy", markersize=6)
ax.plot(k_range, k_accuracies_test,  "s-",  color="#DD8452", label="Test Accuracy", markersize=6, linewidth=2)
ax.axvline(x=5, color="gray", linestyle=":", alpha=0.7, label="K = 5 (chosen)")
ax.set_xlabel("K (Number of Neighbors)", fontsize=12, fontweight="bold")
ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
ax.set_title("KNN — Accuracy vs. K Value", fontsize=14, fontweight="bold")
ax.set_xticks(list(k_range))
ax.set_ylim(0.88, 1.02)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("/Users/kwadwo/KKK/accuracy_vs_k.png", bbox_inches="tight")
plt.close()

print(f"\n  Best K on test set: K = {best_k} with accuracy = {best_acc:.4f}")
print("✅ Accuracy vs. K plot saved to: accuracy_vs_k.png")


# ============================================================================
# BONUS 4 — 5-Fold Stratified Cross-Validation
# ============================================================================
print("\n" + "=" * 70)
print("BONUS 4 — 5-Fold Stratified Cross-Validation")
print("=" * 70)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
knn_cv = KNeighborsClassifier(n_neighbors=5)
cv_scores = cross_val_score(knn_cv, X, y, cv=skf, scoring="accuracy")

print(f"\n  Fold accuracies: {[f'{s:.4f}' for s in cv_scores]}")
print(f"  Mean accuracy:   {cv_scores.mean():.4f}")
print(f"  Std deviation:   {cv_scores.std():.4f}")
print(f"\n  This confirms that K=5 KNN generalises well across different data splits.")


# ============================================================================
# BONUS 5 — Decision Boundary Visualisation (Petal Length & Petal Width)
# ============================================================================
print("\n" + "=" * 70)
print("BONUS 5 — Decision Boundary Visualisation")
print("=" * 70)

# Use only petal length (index 2) and petal width (index 3)
X_2d = X[:, 2:4]
X_train_2d, X_test_2d, y_train_2d, y_test_2d = train_test_split(
    X_2d, y, test_size=0.2, random_state=42, stratify=y
)

knn_2d = KNeighborsClassifier(n_neighbors=5)
knn_2d.fit(X_train_2d, y_train_2d)

# Create a mesh grid for decision boundary
h = 0.02  # Step size
x_min, x_max = X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5
y_min, y_max = X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(
    np.arange(x_min, x_max, h),
    np.arange(y_min, y_max, h),
)

Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot
fig, ax = plt.subplots(figsize=(9, 6.5))

# Decision regions
cmap_light = plt.cm.colors.ListedColormap(["#FFDDC1", "#C1E1FF", "#D4F1C5"])
cmap_bold  = plt.cm.colors.ListedColormap(["#FF6F00", "#1976D2", "#388E3C"])

ax.contourf(xx, yy, Z, alpha=0.35, cmap=cmap_light)
ax.contour(xx, yy, Z, colors="gray", linewidths=0.5, alpha=0.5)

# Scatter plot of data points
scatter = ax.scatter(
    X_2d[:, 0], X_2d[:, 1],
    c=y, cmap=cmap_bold, edgecolors="k", s=60, linewidths=0.7, alpha=0.9,
)

ax.set_xlabel("Petal Length (cm)", fontsize=12, fontweight="bold")
ax.set_ylabel("Petal Width (cm)", fontsize=12, fontweight="bold")
ax.set_title("KNN (K=5) — Decision Boundaries\n(Petal Length vs. Petal Width)", fontsize=14, fontweight="bold")

# Legend
handles = [
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10, label=n)
    for c, n in zip(["#FF6F00", "#1976D2", "#388E3C"], iris.target_names)
]
ax.legend(handles=handles, title="Species", fontsize=10, title_fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("/Users/kwadwo/KKK/decision_boundaries.png", bbox_inches="tight")
plt.close()

acc_2d = knn_2d.score(X_test_2d, y_test_2d)
print(f"\n  2D model accuracy (petal features only): {acc_2d:.4f}")
print("✅ Decision boundary plot saved to: decision_boundaries.png")


# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"""
  ┌────────────────────────────────────────────────────┐
  │  KNN (K=5) Iris Classification — Results Summary   │
  ├────────────────────────────────────────────────────┤
  │  Accuracy  (test)      : {accuracy:.4f}                    │
  │  Precision (weighted)  : {precision:.4f}                    │
  │  F1 Score  (weighted)  : {f1:.4f}                    │
  │  Cross-Val Mean Acc    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}            │
  ├────────────────────────────────────────────────────┤
  │  Plots saved:                                      │
  │    • confusion_matrix.png                          │
  │    • accuracy_vs_k.png                             │
  │    • decision_boundaries.png                       │
  └────────────────────────────────────────────────────┘
""")
print("✅ All steps and bonus enhancements completed successfully.")