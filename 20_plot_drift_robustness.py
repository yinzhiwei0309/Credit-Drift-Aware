from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT / "outputs/tables/drift_robustness"
    / "20261127T091026_993906Z"
    / "robustness_strategy_summary.csv"
)
OUT = SOURCE.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# 注册服务器上已有的字体。
font_dir = Path.home() / ".local/share/fonts"
if font_dir.exists():
    for pattern in ("*.ttf", "*.TTF", "*.otf"):
        for path in font_dir.rglob(pattern):
            try:
                font_manager.fontManager.addfont(str(path))
            except Exception:
                pass

available = {f.name for f in font_manager.fontManager.ttflist}
if "Times New Roman" in available:
    font = "Times New Roman"
else:
    font = "DejaVu Serif"
    warnings.warn(
        "未找到Times New Roman，暂用DejaVu Serif；"
        "安装新罗马字体后重新运行即可。"
    )

plt.rcParams.update({
    "font.family": font,
    "font.size": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
})

mechanisms = [
    "baseline_flip_first6",
    "half_change_first6",
    "flip_last6",
]
labels = [
    "First six\nsign reversal",
    "First six\nhalf change",
    "Last six\nsign reversal",
]
strategies = [
    ("fixed", "Fixed", "#667085", "o"),
    ("periodic_4", "Periodic-4", "#287CA3", "s"),
    ("periodic_8", "Periodic-8", "#398F80", "^"),
    ("brier_trigger", "Brier-triggered", "#D39532", "D"),
    ("auc_trigger", "AUC-triggered", "#8054A5", "P"),
    ("adwin_trigger", "ADWIN-triggered", "#BC5B58", "X"),
]

df = pd.read_csv(SOURCE)
required = {
    "mechanism", "strategy", "seed", "roc_auc", "retrain_count"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"缺少列：{sorted(missing)}")

if df.duplicated(["mechanism", "strategy", "seed"]).any():
    raise ValueError("存在重复的机制、策略、种子组合。")

for mechanism in mechanisms:
    for strategy, _, _, _ in strategies:
        part = df[
            df.mechanism.eq(mechanism)
            & df.strategy.eq(strategy)
        ]
        if set(part.seed) != set(range(42, 62)) or len(part) != 20:
            raise ValueError(
                f"{mechanism}/{strategy}：需要42—61共20个种子。"
            )
        if not np.isfinite(
            part[["roc_auc", "retrain_count"]].to_numpy()
        ).all():
            raise ValueError("指标存在缺失值或非有限值。")

fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
offsets = np.linspace(-0.32, 0.32, len(strategies))
rng = np.random.default_rng(20261127)
summary_rows = []

for i, mechanism in enumerate(mechanisms):
    for offset, (strategy, label, color, marker) in zip(
        offsets, strategies
    ):
        part = df[
            df.mechanism.eq(mechanism)
            & df.strategy.eq(strategy)
        ].sort_values("seed")

        x = i + offset
        jitter = rng.uniform(-0.018, 0.018, size=len(part))

        for ax, metric in zip(
            axes, ["roc_auc", "retrain_count"]
        ):
            values = part[metric].to_numpy(dtype=float)
            mean = values.mean()
            sd = values.std(ddof=1)

            ax.scatter(
                x + jitter, values,
                s=18, color=color, alpha=0.26,
                edgecolors="none", zorder=2,
            )

            if metric == "roc_auc":
                ax.errorbar(
                    x, mean, yerr=sd,
                    color=color, linewidth=1.5,
                    capsize=4, zorder=3,
                )

            ax.scatter(
                x, mean, marker=marker,
                s=85, color=color,
                edgecolors="white", linewidths=0.7,
                zorder=4,
            )

            summary_rows.append({
                "mechanism": mechanism,
                "strategy": strategy,
                "metric": metric,
                "n_seeds": len(values),
                "mean": mean,
                "sample_sd": sd,
            })

for ax, panel in zip(axes, ["(a)", "(b)"]):
    ax.set_xticks(range(len(mechanisms)), labels)
    ax.set_xlim(-0.52, 2.52)
    ax.set_xlabel("Coefficient-change setting")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.text(
        -0.10, 1.04, panel,
        transform=ax.transAxes,
        fontsize=14, fontweight="bold",
    )

axes[0].set_ylabel("Full-test ROC-AUC")
axes[1].set_ylabel("Retraining count")
axes[1].set_yticks(range(5))
axes[1].set_ylim(-0.20, 4.35)

handles = [
    Line2D(
        [], [], linestyle="none",
        marker=marker, color=color,
        markersize=8, label=label,
    )
    for _, label, color, marker in strategies
]
fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.005),
    ncol=3, frameon=False,
    columnspacing=1.8, handletextpad=0.5,
)
fig.subplots_adjust(
    left=0.075, right=0.985,
    top=0.93, bottom=0.29,
    wspace=0.25,
)

stem = OUT / "drift_mechanism_sensitivity"
for extension in ("png", "pdf", "svg"):
    path = stem.with_suffix(f".{extension}")
    fig.savefig(
        path, dpi=600,
        bbox_inches="tight", facecolor="white",
    )
    print(f"已保存：{path}")

pd.DataFrame(summary_rows).to_csv(
    OUT / "drift_mechanism_sensitivity_plot_data.csv",
    index=False, encoding="utf-8-sig",
)
plt.close(fig)
print(f"字体：{font}")
