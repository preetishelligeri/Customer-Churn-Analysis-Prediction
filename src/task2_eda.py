"""Task 2: Exploratory Data Analysis"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from common import CLEAN, FIG, OUT

sns.set_theme(style="whitegrid", palette="Set2")
df = pd.read_csv(CLEAN)
res = []

# 1. Overall churn rate
rate = df.Churn_flag.mean() * 100
res.append(f"Overall churn rate: {rate:.2f}% ({df.Churn_flag.sum()} of {len(df)} customers)")
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
df.Churn.value_counts().plot.pie(ax=ax[0], autopct="%1.1f%%", colors=["#66c2a5", "#fc8d62"], startangle=90)
ax[0].set_ylabel(""); ax[0].set_title("Overall Churn Rate")
sns.countplot(data=df, x="Churn", ax=ax[1]); ax[1].set_title("Churn Count")
plt.tight_layout(); plt.savefig(FIG / "eda_01_churn_rate.png", dpi=150); plt.close()

# 2. Demographics
demo = ["gender", "SeniorCitizen", "Partner", "Dependents"]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for i, c in enumerate(demo):
    sns.countplot(data=df, x=c, ax=axes[0, i]); axes[0, i].set_title(f"Customers by {c}")
    r = df.groupby(c).Churn_flag.mean() * 100
    sns.barplot(x=r.index, y=r.values, ax=axes[1, i]); axes[1, i].set_title(f"Churn % by {c}")
    for p in axes[1, i].patches: axes[1, i].annotate(f"{p.get_height():.1f}", (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom")
    res.append(f"Churn % by {c}: " + ", ".join(f"{k}={v:.1f}%" for k, v in r.items()))
plt.tight_layout(); plt.savefig(FIG / "eda_02_demographics.png", dpi=150); plt.close()

# 3. Tenure
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df.tenure, bins=36, kde=True, ax=ax[0]); ax[0].set_title("Tenure Distribution (months)")
sns.histplot(data=df, x="tenure", hue="Churn", bins=36, multiple="stack", ax=ax[1]); ax[1].set_title("Tenure by Churn")
plt.tight_layout(); plt.savefig(FIG / "eda_03_tenure.png", dpi=150); plt.close()
res.append(f"Tenure: mean={df.tenure.mean():.1f}, median={df.tenure.median():.0f}; churned mean={df[df.Churn=='Yes'].tenure.mean():.1f} vs retained mean={df[df.Churn=='No'].tenure.mean():.1f}")

# 4. Contract / payment method
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for a, c in zip(ax, ["Contract", "PaymentMethod"]):
    r = (df.groupby(c).Churn_flag.mean() * 100).sort_values()
    sns.barplot(x=r.values, y=r.index, ax=a); a.set_title(f"Churn % by {c}"); a.set_xlabel("Churn %")
    for p in a.patches: a.annotate(f"{p.get_width():.1f}%", (p.get_width(), p.get_y()+p.get_height()/2), va="center")
    res.append(f"Churn % by {c}: " + ", ".join(f"{k}={v:.1f}%" for k, v in r.items()))
    chi2, p, *_ = stats.chi2_contingency(pd.crosstab(df[c], df.Churn))
    res.append(f"  Chi-square test {c} vs Churn: chi2={chi2:.1f}, p={p:.2e}")
plt.tight_layout(); plt.savefig(FIG / "eda_04_contract_payment.png", dpi=150); plt.close()

# extra: services + charges + correlation
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=ax[0]); ax[0].set_title("Monthly Charges vs Churn")
r = (df.groupby("InternetService").Churn_flag.mean() * 100)
sns.barplot(x=r.index, y=r.values, ax=ax[1]); ax[1].set_title("Churn % by Internet Service")
plt.tight_layout(); plt.savefig(FIG / "eda_05_charges_internet.png", dpi=150); plt.close()
res.append("Churn % by InternetService: " + ", ".join(f"{k}={v:.1f}%" for k, v in r.items()))
num = df[["tenure", "MonthlyCharges", "TotalCharges", "Churn_flag"]]
plt.figure(figsize=(6, 5)); sns.heatmap(num.corr(), annot=True, cmap="coolwarm", fmt=".2f"); plt.title("Correlation Heatmap")
plt.tight_layout(); plt.savefig(FIG / "eda_06_correlation.png", dpi=150); plt.close()
(OUT / "task2_results.txt").write_text("\n".join(res)); print("\n".join(res))
