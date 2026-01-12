import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve

data = pd.read_csv("drug_discovery_dataset.csv")

X = data.drop("activity", axis=1)
y = data["activity"]

X = X.fillna(X.mean())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

rf_before_pca = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_before_pca.fit(X_train, y_train)
y_pred_before = rf_before_pca.predict(X_test)
y_prob_before = rf_before_pca.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred_before))

pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

X_train_pca, X_test_pca, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42, stratify=y
)

rf_after_pca = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_after_pca.fit(X_train_pca, y_train)
y_pred_after = rf_after_pca.predict(X_test_pca)
y_prob_after = rf_after_pca.predict_proba(X_test_pca)[:, 1]

print(classification_report(y_test, y_pred_after))

print("Accuracy:", accuracy_score(y_test, y_pred_after))
print("Precision:", precision_score(y_test, y_pred_after))
print("Recall:", recall_score(y_test, y_pred_after))
print("F1-score:", f1_score(y_test, y_pred_after))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_after))

cm = confusion_matrix(y_test, y_pred_after)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

fpr, tpr, _ = roc_curve(y_test, y_prob_after)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

cv_scores = cross_val_score(
    rf_after_pca, X_pca, y, cv=5, scoring="roc_auc"
)

print("Cross-Validation Scores:", cv_scores)
print("Mean ROC-AUC:", cv_scores.mean())

importances = rf_before_pca.feature_importances_
features = X.columns

feature_importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print(feature_importance_df.head(10))
