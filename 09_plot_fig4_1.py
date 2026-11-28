from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

SHOCK_WEEK = 75
FIRST_LABEL_WEEK = 83
EXPECTED_WEEKS = list(range(73, 92))


def load_timeline(folder, metric):
    path = TABLES / folder / "02_weekly_timeline.csv"
    timeline = pd.read_csv(path)
    rows = timeline.loc[timeline["strategy"].eq("drift")].sort_values("week")
    if rows["week"].tolist() != EXPECTED_WEEKS:
        raise ValueError(f"{path}: expected one drift-strategy row per week (73–91).")

    thresholds = rows["alarm_threshold"].dropna().unique()
    if len(thresholds) != 1 or rows[metric].isna().all():
        raise ValueError(f"{path}: check the alarm threshold and monitoring scores.")
    return rows, float(thresholds[0])


auc, auc_threshold = load_timeline("auc_trigger", "monitor_auc")
brier, brier_threshold = load_timeline("constant_rate_drift", "monitor_brier")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

fig, (ax_auc, ax_brier) = plt.subplots(
    2, 1, figsize=(8.3, 5.1), sharex=True, layout="constrained"
)

panels = [
    (ax_auc, auc, "monitor_auc", auc_threshold,
     "(a) ROC-AUC monitoring", "Rolling ROC-AUC", "#17649E"),
    (ax_brier, brier, "monitor_brier", brier_threshold,
     "(b) Brier score monitoring", "Rolling Brier score", "#287D68"),
]

for ax, rows, metric, threshold, title, ylabel, color in panels:
    ax.plot(
        rows["week"], rows[metric],
        color=color, linewidth=1.8, marker="o", markersize=3,
        label=ylabel,
    )
    ax.axhline(
        threshold, color="#444444", linestyle="--", linewidth=1.2,
        label=f"Alarm threshold ({threshold:.4f})",
    )
    ax.axvline(
        SHOCK_WEEK, color="#777777", linestyle=":", linewidth=1.3,
        label="Simulated shock (week 75)" if ax is ax_auc else "_nolegend_",
    )
    ax.axvline(
        FIRST_LABEL_WEEK, color="#B44932", linestyle="-.", linewidth=1.3,
        label="First affected labels available (week 83)"
        if ax is ax_auc else "_nolegend_",
    )
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)

updates = auc.loc[auc["retrained_after_prediction"].eq(True)]
ax_auc.scatter(
    updates["week"], updates["monitor_auc"],
    s=64, facecolors="white", edgecolors="#17649E",
    linewidths=1.5, zorder=5, label="Retraining at week end",
)

ax_auc.legend(
    loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8
)
ax_brier.legend(
    loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8
)
ax_brier.set_xlabel("Monitoring week")
ax_brier.set_xticks(EXPECTED_WEEKS)
ax_brier.set_xlim(72.6, 91.4)

FIGURES.mkdir(parents=True, exist_ok=True)
output = FIGURES / "Fig4-1_constant_rate_drift"
fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight")
plt.close(fig)

print("ROC-AUC 重训周：", updates["week"].tolist())
print("已输出：", output.with_suffix(".pdf"))
print("已输出：", output.with_suffix(".png"))
