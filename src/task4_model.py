"""Task 4: Churn Prediction Model (Logistic Regression + comparison models)"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve, classification_report)
from common import ENCODED, FIG, OUT

sns.set_theme(style="whitegrid")
d = pd.read_csv(ENCODED)
X, y = d.drop(columns="Churn_flag"), d.Churn_flag
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Logistic Regression (balanced)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42),
}
rows, probs, res = [], {}, []
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for n, m in models.items():
    m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]; pr = m.predict(Xte); probs[n] = p
    rows.append(dict(Model=n, Accuracy=accuracy_score(yte, pr), Precision=precision_score(yte, pr), Recall=recall_score(yte, pr),
                     F1=f1_score(yte, pr), ROC_AUC=roc_auc_score(yte, p),
                     CV_AUC=cross_val_score(m, X, y, cv=cv, scoring="roc_auc").mean()))
tab = pd.DataFrame(rows).round(3); res.append(tab.to_string(index=False)); tab.to_csv(OUT / "task4_model_comparison.csv", index=False)

best = models["Logistic Regression (balanced)"]
res.append("\nClassification report (Logistic Regression, balanced):\n" + classification_report(yte, best.predict(Xte), target_names=["Stay", "Churn"]))
cm = confusion_matrix(yte, best.predict(Xte))
plt.figure(figsize=(5, 4)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix"); plt.tight_layout(); plt.savefig(FIG / "model_01_confusion.png", dpi=150); plt.close()
plt.figure(figsize=(6, 5))
for n, p in probs.items():
    f, t, _ = roc_curve(yte, p); plt.plot(f, t, label=f"{n} (AUC={roc_auc_score(yte, p):.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curves"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "model_02_roc.png", dpi=150); plt.close()
coef = pd.Series(best[-1].coef_[0], index=X.columns).sort_values()
top = pd.concat([coef.head(8), coef.tail(8)])
plt.figure(figsize=(8, 6)); top.plot.barh(color=["#66c2a5" if v < 0 else "#fc8d62" for v in top]); plt.title("Top Drivers (standardised coefficients)\norange = raises churn risk, green = lowers")
plt.tight_layout(); plt.savefig(FIG / "model_03_coefficients.png", dpi=150); plt.close()
res.append("\nTop churn-increasing drivers:\n" + coef.tail(6)[::-1].round(3).to_string())
res.append("\nTop churn-reducing drivers:\n" + coef.head(6).round(3).to_string())
(OUT / "task4_results.txt").write_text("\n".join(res)); print("\n".join(res))
