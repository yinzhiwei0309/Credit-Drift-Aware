from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
FONTS = ROOT / "fonts"

WEEKS = list(range(73, 92))
SHOCK_WEEK = 75
FIRST_LABEL_WEEK = 83
FONT_FAMILY = "Times New Roman"
FONT_SIZE = 14


def configure_font():
    """使用工程目录或服务器中已安装的 Times New Roman。"""
    for filename in ("times.ttf", "timesbd.ttf"):
        path = FONTS / filename
        if path.is_file():
            font_manager.fontManager.addfont(str(path))

    try:
        font_path = font_manager.findfont(
            font_manager.FontProperties(family=FONT_FAMILY),
            fallback_to_default=False,
        )
    except ValueError:
        raise SystemExit(
            f"找不到 {FONT_FAMILY}。请把 times.ttf 上传到 {FONTS} 后重新运行。"
        )

    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })
    print(f"使用字体：{font_path}")


def load_timeline(folder, metric):
    """读取漂移触发策略的逐周监测记录和阈值。"""
    path = TABLES / folder / "02_weekly_timeline.csv"
    if not path.is_file():
        raise SystemExit(f"找不到实验结果：{path}")

    table = pd.read_csv(path)
    required = {
        "week", "strategy", metric,
        "alarm_threshold", "retrained_after_prediction",
    }
    missing = required.difference(table.columns)
    if missing:
        raise SystemExit(f"{path.name} 缺少字段：{', '.join(sorted(missing))}")

    rows = table.loc[table["strategy"].eq("drift")].sort_values("week")
    if rows["week"].tolist() != WEEKS:
        raise SystemExit(f"{path} 应包含第 73–91 周，每周一条 drift 记录。")

    thresholds = rows["alarm_threshold"].dropna().unique()
    if len(thresholds) != 1 or rows[metric].isna().all():
        raise SystemExit(f"{path} 中的监测分数或阈值需要核对。")

    return rows, float(thresholds[0])


def draw_panel(ax, rows, metric, threshold, title, ylabel, color):
    ax.plot(
        rows["week"], rows[metric],
        color=color, linewidth=2.0, marker="o", markersize=4,
        label=ylabel, zorder=3,
    )
    ax.axhline(
        threshold, color="#444444", linestyle="--", linewidth=1.3,
        label=f"Alarm threshold ({threshold:.4f})",
    )
    shock_line = ax.axvline(
        SHOCK_WEEK, color="#777777", linestyle=":", linewidth=1.4,
    )
    label_line = ax.axvline(
        FIRST_LABEL_WEEK, color="#B44932", linestyle="-.", linewidth=1.4,
    )

    ax.set_title(title, loc="left", pad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.set_xlim(72.6, 91.4)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    ax.set_axisbelow(True)
    return shock_line, label_line


def main():
    configure_font()

    auc, auc_threshold = load_timeline("auc_trigger", "monitor_auc")
    brier, brier_threshold = load_timeline(
        "constant_rate_drift", "monitor_brier"
    )

    fig, (ax_auc, ax_brier) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True
    )
    fig.subplots_adjust(
        left=0.13, right=0.68, top=0.91, bottom=0.12, hspace=0.42
    )

    shock_line, label_line = draw_panel(
        ax_auc, auc, "monitor_auc", auc_threshold,
        "ROC-AUC monitoring", "Rolling ROC-AUC", "#17649E",
    )
    draw_panel(
        ax_brier, brier, "monitor_brier", brier_threshold,
        "Brier score monitoring", "Rolling Brier score", "#287D68",
    )

    updates = auc.loc[auc["retrained_after_prediction"].eq(True)]
    ax_auc.scatter(
        updates["week"], updates["monitor_auc"],
        s=82, facecolors="white", edgecolors="#17649E",
        linewidths=1.7, zorder=5, label="Retraining at week end",
    )

    # 使用画布坐标，让两个子图编号在纵轴标题左侧对齐。
    for ax, label in ((ax_auc, "(a)"), (ax_brier, "(b)")):
        fig.text(
            0.025, ax.get_position().y1 + 0.012, label,
            ha="left", va="bottom", fontsize=FONT_SIZE,
        )

    handles, labels = ax_auc.get_legend_handles_labels()
    ax_auc.legend(
        [*handles, shock_line, label_line],
        [*labels, "Simulated shock (week 75)",
         "First affected labels available\n(week 83)"],
        loc="upper left", bbox_to_anchor=(1.02, 1.02),
        borderaxespad=0, frameon=False,
    )
    ax_brier.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.02),
        borderaxespad=0, frameon=False,
    )

    ax_brier.set_xticks(WEEKS)
    ax_brier.set_xlabel("Monitoring week", labelpad=8)

    FIGURES.mkdir(parents=True, exist_ok=True)
    output = FIGURES / "Fig4-1_constant_rate_drift_TNR14"

    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(
        output.with_suffix(".tiff"), dpi=600, facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)

    print("ROC-AUC 策略重训周：", updates["week"].tolist())
    for extension in (".png", ".pdf", ".tiff"):
        print("已输出：", output.with_suffix(extension))


if __name__ == "__main__":
    main()
