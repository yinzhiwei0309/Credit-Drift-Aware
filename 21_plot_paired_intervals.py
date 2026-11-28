from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = (
    ROOT / "outputs/tables/adwin_comparison"
    / "20261127T062856_849676Z"
    / "paired_budget_analysis_20261127T085149_730041Z"
)
OUT = SOURCE_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# 查找条件漂移的配对种子区间，避免误读真实标签区块区间。
required = {
    "first", "second", "metric",
    "mean_delta", "ci95_lower", "ci95_upper",
}
comparators = ["fixed", "periodic_4", "periodic_8", "adwin_trigger"]
metrics = ["roc_auc", "average_precision", "brier"]
candidates = []

for path in sorted(SOURCE_DIR.glob("*.csv")):
    header = pd.read_csv(path, nrows=0)
    if not required.issubset(header.columns):
        continue

    df = pd.read_csv(path)

    if "scenario" in df.columns:
        df = df[df["scenario"].eq("semi_conditional")]

    df = df[
        df["first"].eq("auc_trigger")
        & df["second"].isin(comparators)
        & df["metric"].isin(metrics)
    ].copy()

    if len(df) != 12:
        continue
    if df.duplicated(["second", "metric"]).any():
        continue

    # 核对是否为已报告的条件漂移结果。
    check = df[
        df["second"].eq("fixed")
        & df["metric"].eq("roc_auc")
    ]
    if len(check) == 1 and np.isclose(
        check["mean_delta"].iloc[0], 0.02695223,
        rtol=0, atol=0.000002,
    ):
        candidates.append((path, df))

if not candidates:
    raise RuntimeError(
        "未找到条件漂移配对区间CSV。请检查SOURCE_DIR路径及文件列名。"
    )

source, df = candidates[0]
check_cols = [
    "second", "metric", "mean_delta",
    "ci95_lower", "ci95_upper",
]
reference = df[check_cols].sort_values(
    ["second", "metric"]
).reset_index(drop=True)

for other_path, other in candidates[1:]:
    other = other[check_cols].sort_values(
        ["second", "metric"]
    ).reset_index(drop=True)
    if not reference.equals(other):
        raise RuntimeError(
            f"发现多份不一致的区间文件：{source} 和 {other_path}"
        )

print(f"读取统计结果：{source}")

# 字体
font_dir = Path.home() / ".local/share/fonts"
if font_dir.exists():
    for pattern in ("*.ttf", "*.TTF", "*.otf"):
        for path in font_dir.rglob(pattern):
            try:
                font_manager.fontManager.addfont(str(path))
            except Exception:
                pass

available = {f.name for f in font_manager.fontManager.ttflist}
font = (
    "Times New Roman"
    if "Times New Roman" in available
    else "DejaVu Serif"
)
if font != "Times New Roman":
    warnings.warn("未找到Times New Roman，暂用DejaVu Serif。")

plt.rcParams.update({
    "font.family": font,
    "font.size": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

labels = ["Fixed", "Periodic-4", "Periodic-8", "ADWIN-triggered"]
colors = ["#667085", "#287CA3", "#398F80", "#BC5B58"]
axis_labels = [
    "ROC-AUC difference\n(higher favours AUC-triggered)",
    "AP difference\n(higher favours AUC-triggered)",
    "Brier difference\n(lower favours AUC-triggered)",
]

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4.8), sharey=True
)
y = np.arange(len(comparators))

for ax, metric, xlabel, panel in zip(
    axes, metrics, axis_labels, ["(a)", "(b)", "(c)"]
):
    block = df[df["metric"].eq(metric)].set_index(
        "second"
    ).loc[comparators]

    values = block[
        ["mean_delta", "ci95_lower", "ci95_upper"]
    ].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("区间数据含缺失值或非有限值。")

    for position, (_, row), color in zip(
        y, block.iterrows(), colors
    ):
        mean = row["mean_delta"]
        low = row["ci95_lower"]
        high = row["ci95_upper"]
        if low > high:
            raise ValueError("区间上下限顺序错误。")

        ax.hlines(
            position, low, high,
            color=color, linewidth=2.2, zorder=2,
        )
        ax.vlines(
            [low, high],
            position - 0.07, position + 0.07,
            color=color, linewidth=1.3,
        )
        ax.scatter(
            mean, position,
            s=65, color=color,
            edgecolors="white", linewidths=0.6,
            zorder=3,
        )

    ax.axvline(
        0, color="#555555", linestyle="--",
        linewidth=1, zorder=1,
    )

    # 包含零点及全部区间。
    lower = min(0.0, values[:, 1].min())
    upper = max(0.0, values[:, 2].max())
    span = upper - lower
    pad = max(span * 0.12, 1e-6)
    ax.set_xlim(lower - pad, upper + pad)

    ax.set_xlabel(xlabel, labelpad=12)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.ticklabel_format(
        axis="x", style="sci",
        scilimits=(-3, 3), useMathText=True,
    )
    ax.text(
        -0.04, 1.06, panel,
        transform=ax.transAxes,
        fontsize=14, fontweight="bold",
    )

axes[0].set_ylabel("Comparator")
axes[0].invert_yaxis()
axes[0].set_ylim(3.5, -0.5)

fig.subplots_adjust(
    left=0.13, right=0.985,
    top=0.88, bottom=0.27,
    wspace=0.27,
)

stem = OUT / "conditional_drift_paired_intervals"
for extension in ("png", "pdf", "svg"):
    path = stem.with_suffix(f".{extension}")
    fig.savefig(
        path, dpi=600,
        bbox_inches="tight", facecolor="white",
    )
    print(f"已保存：{path}")

df.to_csv(
    OUT / "conditional_drift_paired_intervals_plot_data.csv",
    index=False, encoding="utf-8-sig",
)
plt.close(fig)
print(f"字体：{font}")
