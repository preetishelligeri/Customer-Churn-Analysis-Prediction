"""Task 3: Customer Segmentation (tenure, monthly charges, contract)"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from common import CLEAN, FIG, OUT, ROOT

sns.set_theme(style="whitegrid", palette="Set2")
df = pd.read_csv(CLEAN)
df["TenureSegment"] = pd.cut(df.tenure, [-1, 12, 24, 48, 72], labels=["0-12 m (New)", "13-24 m", "25-48 m", "49-72 m (Loyal)"])
df["ChargeSegment"] = pd.cut(df.MonthlyCharges, [0, 35, 70, 200], labels=["Low (<=35)", "Medium (35-70)", "High (>70)"])
res = []
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, c in zip(ax, ["TenureSegment", "ChargeSegment", "Contract"]):
    t = df.groupby(c, observed=True).agg(Customers=("Churn_flag", "size"), ChurnRate=("Churn_flag", "mean"))
    t["ChurnRate"] *= 100
    res.append(f"\n{c}\n{t.round(1).to_string()}")
    sns.barplot(x=t.index.astype(str), y=t.ChurnRate.values, ax=a); a.set_title(f"Churn % by {c}"); a.set_ylabel("Churn %")
    a.tick_params(axis="x", rotation=15)
    for p in a.patches: a.annotate(f"{p.get_height():.1f}", (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom")
plt.tight_layout(); plt.savefig(FIG / "seg_01_churn_by_segment.png", dpi=150); plt.close()

# combined segment heatmap
pv = df.pivot_table(index="TenureSegment", columns="Contract", values="Churn_flag", aggfunc="mean", observed=True) * 100
plt.figure(figsize=(7, 4.5)); sns.heatmap(pv, annot=True, fmt=".1f", cmap="Reds"); plt.title("Churn % : Tenure x Contract")
plt.tight_layout(); plt.savefig(FIG / "seg_02_tenure_contract_heatmap.png", dpi=150); plt.close()
res.append(f"\nChurn % Tenure x Contract\n{pv.round(1).to_string()}")

# Combined named segments
def label(r):
    if r.Contract == "Month-to-month" and r.tenure <= 12 and r.MonthlyCharges > 70: return "High-risk: new, month-to-month, high bill"
    if r.Contract == "Month-to-month" and r.tenure <= 12: return "At-risk: new, month-to-month"
    if r.Contract != "Month-to-month" and r.tenure > 24: return "Loyal: long tenure, contracted"
    return "Core / Other"
df["Segment"] = df.apply(label, axis=1)
t = df.groupby("Segment").agg(Customers=("Churn_flag", "size"), ChurnRate=("Churn_flag", "mean"), AvgMonthly=("MonthlyCharges", "mean"))
t["ChurnRate"] *= 100
res.append(f"\nCombined business segments\n{t.round(1).sort_values('ChurnRate', ascending=False).to_string()}")
df.to_csv(ROOT / "data" / "telco_segmented.csv", index=False)
(OUT / "task3_results.txt").write_text("\n".join(res)); print("\n".join(res))
