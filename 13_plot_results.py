from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm


STRATEGIES = [
    "fixed",
    "periodic_4",
    "periodic_8",
    "brier_trigger",
    "auc_trigger",
]

LABELS = dict(zip(STRATEGIES, [
    "Fixed",
    "Periodic-4",
    "Periodic-8",
    "Brier-triggered",
    "AUC-triggered",
]))

COLORS = dict(zip(STRATEGIES, [
    "#555555",
    "#0072B2",
    "#009E73",
    "#E69F00",
    "#CC79A7",
]))

MARKERS = dict(zip(STRATEGIES, [
    "o", "s", "^", "D", "P"
]))


def configure_font(root, explicit_font):
    if explicit_font:
        fm.fontManager.addfont(str(explicit_font))
        name = fm.FontProperties(
            fname=str(explicit_font)
        ).get_name()

        if name != "Times New Roman":
            raise ValueError(
                f"指定字体是{name}，不是Times New Roman。"
            )
    else:
        folders = [
            root / "fonts",
            Path.home() / ".local/share/fonts",
            Path("/usr/share/fonts/truetype/msttcorefonts"),
        ]

        for folder in folders:
            if not folder.exists():
                continue

            for path in folder.rglob("*"):
                if path.suffix.lower() not in (".ttf", ".otf"):
                    continue

                try:
                    fm.fontManager.addfont(str(path))
                except (ValueError, RuntimeError, OSError):
                    pass

    try:
        fm.findfont(
            fm.FontProperties(family="Times New Roman"),
            fallback_to_default=False,
        )
    except ValueError:
        raise SystemExit(
            "缺少Times New Roman字体。"
            "请将times.ttf放入项目fonts文件夹后重新运行。"
        )

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax, panel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18, zorder=0)

    ax.text(
        -0.11, 1.04, panel,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=14,
    )


def save_figure(fig, output, name):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(
            output / f"{name}.{extension}",
            dpi=600,
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(fig)
    print(f"已保存：{output / name}", flush=True)


def read_summary(folder, window, expected_seeds):
    config = json.loads(
        (folder / "config.json").read_text(
            encoding="utf-8"
        )
    )

    if int(config["train_window"]) != window:
        raise ValueError(f"{folder}的训练窗口不匹配。")

    data = pd.read_csv(folder / "strategy_summary.csv")

    data = data.loc[
        (data["scenario"] == "semi_conditional")
        & (data["period"] == "full_test")
    ].copy()

    if data.duplicated(
        ["seed", "label_delay", "strategy"]
    ).any():
        raise ValueError(f"{folder}存在重复结果。")

    expected = set(range(42, 42 + expected_seeds))
    delays = [0, 4, 8] if window == 16 else [8]

    for delay in delays:
        for strategy in STRATEGIES:
            block = data.loc[
                (data["label_delay"] == delay)
                & (data["strategy"] == strategy)
            ]

            if set(block["seed"]) != expected:
                raise ValueError(
                    f"结果不完整：窗口={window}，"
                    f"延迟={delay}，策略={strategy}"
                )

            values = block[
                ["roc_auc", "retrain_count"]
            ].to_numpy()

            if not np.isfinite(values).all():
                raise ValueError("结果包含非有限数值。")

    data["train_window"] = window
    return data, config


def summarize(data, x, metric):
    return (
        data.groupby([x, "strategy"])[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
    )


def comparison_panel(
    ax, statistics, x, levels, ylabel, panel
):
    for i, strategy in enumerate(STRATEGIES):
        block = (
            statistics.loc[
                statistics["strategy"] == strategy
            ]
            .set_index(x)
            .reindex(levels)
        )

        # 小幅水平错位，避免多个策略完全重叠。
        positions = (
            np.arange(len(levels)) + (i - 2) * 0.055
        )

        ax.errorbar(
            positions,
            block["mean"],
            yerr=block["std"].fillna(0),
            color=COLORS[strategy],
            marker=MARKERS[strategy],
            capsize=3,
            linewidth=1.5,
            markersize=6,
            label=LABELS[strategy],
        )

    ax.set_xticks(
        np.arange(len(levels)),
        [str(value) for value in levels],
    )

    ax.set_ylabel(ylabel)
    style_axis(ax, panel)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--main", type=Path)
    parser.add_argument("--window8", type=Path)
    parser.add_argument("--window32", type=Path)
    parser.add_argument("--font", type=Path)
    parser.add_argument(
        "--expected-seeds", type=int, default=20
    )

    args = parser.parse_args()
    root = args.root
    base = root / "outputs/tables/revised"

    main_directory = args.main or (
        base / "20261122T073652_956331Z"
    )

    directories = {
        8: args.window8 or base / "window8_delay8",
        16: main_directory,
        32: args.window32 or base / "window32_delay8",
    }

    configure_font(root, args.font)

    data = {}
    configs = {}

    for window, folder in directories.items():
        data[window], configs[window] = read_summary(
            folder,
            window,
            args.expected_seeds,
        )

    reference_generator = json.loads(
        (
            main_directory
            / "synthetic_generator.json"
        ).read_text(encoding="utf-8")
    )

    # 确保窗口比较使用同一标签生成机制和主要设置。
    for window, folder in directories.items():
        generator = json.loads(
            (
                folder / "synthetic_generator.json"
            ).read_text(encoding="utf-8")
        )

        if generator != reference_generator:
            raise ValueError(
                f"{folder}的半合成标签机制不同。"
            )

        for key in [
            "validation_start",
            "test_start",
            "shock_week",
            "monitor_window",
            "trees",
            "min_apps",
            "min_defaults",
        ]:
            if configs[window][key] != configs[16][key]:
                raise ValueError(
                    f"{folder}的{key}设置不同。"
                )

    output = root / "outputs/figures/revised"
    output.mkdir(parents=True, exist_ok=True)

    shock_week = int(configs[16]["shock_week"])

    # -------------------------------------------------
    # Figure 2：逐周性能、报警指标和模型部署
    # -------------------------------------------------
    weekly_parts = []

    for seed in range(
        42, 42 + args.expected_seeds
    ):
        file = (
            main_directory
            / f"semi_conditional_seed{seed}_delay8"
            / "weekly_timeline.csv"
        )

        weekly = pd.read_csv(file)
        weekly["seed"] = seed

        if weekly.duplicated(
            ["week", "strategy"]
        ).any():
            raise ValueError(f"{file}存在重复记录。")

        if set(weekly["strategy"]) != set(STRATEGIES):
            raise ValueError(f"{file}缺少策略。")

        weekly_parts.append(weekly)

    weekly = pd.concat(
        weekly_parts, ignore_index=True
    )

    calendar_weeks = sorted(
        weekly["week"].unique()
    )

    for _, block in weekly.groupby(
        ["seed", "strategy"]
    ):
        if sorted(block["week"].tolist()) != calendar_weeks:
            raise ValueError("各次运行的评价周不一致。")

    # 每个种子先减去其自己的验证阈值，再汇总。
    weekly["auc_margin"] = (
        weekly["monitor_auc"]
        - weekly["auc_threshold"]
    )

    weekly["brier_margin"] = (
        weekly["monitor_brier"]
        - weekly["brier_threshold"]
    )

    weekly.to_csv(
        output / "Figure2_source.csv",
        index=False,
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10),
        layout="constrained",
    )

    ax = axes[0, 0]

    for strategy in STRATEGIES:
        block = (
            weekly.loc[
                weekly["strategy"] == strategy
            ]
            .groupby("week")["roc_auc"]
            .agg(["mean", "std"])
        )

        x = block.index.to_numpy()
        mean = block["mean"].to_numpy()
        sd = block["std"].fillna(0).to_numpy()

        ax.plot(
            x, mean,
            color=COLORS[strategy],
            marker=MARKERS[strategy],
            markersize=4,
            linewidth=1.5,
            label=LABELS[strategy],
        )

        ax.fill_between(
            x,
            np.clip(mean - sd, 0, 1),
            np.clip(mean + sd, 0, 1),
            color=COLORS[strategy],
            alpha=0.09,
        )

    ax.set_ylabel("Weekly ROC-AUC")
    style_axis(ax, "(a)")

    monitoring_panels = [
        (
            axes[0, 1],
            "auc_trigger",
            "auc_margin",
            "Monitored AUC minus threshold",
            "(b)",
        ),
        (
            axes[1, 0],
            "brier_trigger",
            "brier_margin",
            "Monitored Brier minus threshold",
            "(c)",
        ),
    ]

    for ax, strategy, column, ylabel, panel in monitoring_panels:
        block = (
            weekly.loc[
                weekly["strategy"] == strategy
            ]
            .groupby("week")[column]
            .agg(["mean", "std"])
        )

        x = block.index.to_numpy()
        mean = block["mean"].to_numpy()
        sd = block["std"].fillna(0).to_numpy()

        ax.plot(
            x, mean,
            color=COLORS[strategy],
            marker=MARKERS[strategy],
            markersize=5,
        )

        ax.fill_between(
            x, mean - sd, mean + sd,
            color=COLORS[strategy],
            alpha=0.16,
        )

        ax.axhline(
            0, color="black",
            linestyle="--", linewidth=1,
        )

        ax.set_ylabel(ylabel)
        style_axis(ax, panel)

    for ax in [
        axes[0, 0], axes[0, 1], axes[1, 0]
    ]:
        ax.axvline(
            shock_week,
            color="#777777",
            linestyle=":",
            linewidth=1.3,
        )

        ax.set_xlabel(
            "Application week"
            if ax is axes[0, 0]
            else "Calendar week"
        )

        ax.set_xticks(calendar_weeks[::3])

    # 周末更新，次周部署。
    deployment = weekly.copy()

    deployment["deployment_week"] = (
        deployment["week"] + 1
    )

    deployment["updated"] = (
        deployment["updated_at_week_end"]
        .astype(str)
        .str.lower()
        .eq("true")
        .astype(float)
    )

    deployment_rate = (
        deployment
        .groupby(["strategy", "deployment_week"])["updated"]
        .mean()
        .unstack()
        .reindex(
            index=STRATEGIES,
            columns=calendar_weeks,
        )
        .fillna(0)
    )

    deployment_rate.to_csv(
        output / "Figure2_deployment_fraction.csv"
    )

    ax = axes[1, 1]

    image = ax.imshow(
        deployment_rate.to_numpy(),
        origin="upper",
        aspect="auto",
        vmin=0,
        vmax=1,
        cmap="Blues",
        extent=[
            calendar_weeks[0] - 0.5,
            calendar_weeks[-1] + 0.5,
            len(STRATEGIES) - 0.5,
            -0.5,
        ],
    )

    ax.set_yticks(
        range(len(STRATEGIES)),
        [LABELS[s] for s in STRATEGIES],
    )
    ax.set_xticks(calendar_weeks[::3])
    ax.set_xlabel("Deployment week")

    ax.text(
        -0.11, 1.04, "(d)",
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=14,
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Fraction of label seeds",
        shrink=0.8,
    )

    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )

    save_figure(
        fig, output, "Figure2_monitoring"
    )

    # -------------------------------------------------
    # Figure 3：标签延迟
    # -------------------------------------------------
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
        layout="constrained",
    )

    for ax, metric, ylabel, panel in [
        (
            axes[0], "roc_auc",
            "Full-test ROC-AUC", "(a)",
        ),
        (
            axes[1], "retrain_count",
            "Retraining count", "(b)",
        ),
    ]:
        statistics = summarize(
            data[16],
            "label_delay",
            metric,
        )

        statistics.to_csv(
            output / f"Figure3_{metric}_source.csv",
            index=False,
        )

        comparison_panel(
            ax,
            statistics,
            "label_delay",
            [0, 4, 8],
            ylabel,
            panel,
        )

        ax.set_xlabel("Label delay (weeks)")

    axes[1].set_ylim(-0.2, 4.6)
    axes[1].set_yticks(range(5))

    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )

    save_figure(
        fig, output, "Figure3_label_delay"
    )

    # -------------------------------------------------
    # Figure 4：训练窗口与冲击后训练样本占比
    # -------------------------------------------------
    window_results = pd.concat(
        [
            frame.loc[
                frame["label_delay"] == 8
            ]
            for frame in data.values()
        ],
        ignore_index=True,
    )

    composition_rows = []

    for window, folder in directories.items():
        for seed in range(
            42, 42 + args.expected_seeds
        ):
            events = pd.read_csv(
                folder
                / f"semi_conditional_seed{seed}_delay8"
                / "update_events.csv"
            )

            events = events.loc[
                events["strategy"] == "auc_trigger"
            ].sort_values("update_week")

            if events.empty:
                raise ValueError(
                    f"窗口{window}、种子{seed}没有AUC更新；"
                    "不能将缺少训练组成记为0。"
                )

            last = events.iloc[-1]

            composition_rows.append({
                "train_window": window,
                "seed": seed,
                "update_week": int(
                    last["update_week"]
                ),
                "share": (
                    100
                    * float(last["post_shock_fraction"])
                ),
            })

    composition = pd.DataFrame(
        composition_rows
    )

    composition.to_csv(
        output / "Figure4_composition_source.csv",
        index=False,
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
        layout="constrained",
    )

    statistics = summarize(
        window_results,
        "train_window",
        "roc_auc",
    )

    statistics.to_csv(
        output / "Figure4_auc_source.csv",
        index=False,
    )

    comparison_panel(
        axes[0],
        statistics,
        "train_window",
        [8, 16, 32],
        "Full-test ROC-AUC",
        "(a)",
    )

    shares = (
        composition
        .groupby("train_window")["share"]
        .agg(["mean", "std"])
        .reindex([8, 16, 32])
    )

    axes[1].errorbar(
        range(3),
        shares["mean"],
        yerr=shares["std"].fillna(0),
        color=COLORS["auc_trigger"],
        marker="P",
        markersize=8,
        capsize=4,
        linewidth=1.8,
    )

    axes[1].set_xticks(
        range(3), ["8", "16", "32"]
    )
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel(
        "Post-shock training samples (%)"
    )
    style_axis(axes[1], "(b)")

    for x, value in enumerate(shares["mean"]):
        axes[1].annotate(
            f"{value:.2f}%",
            (x, value),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
        )

    for ax in axes:
        ax.set_xlabel("Training window (weeks)")

    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )

    save_figure(
        fig, output, "Figure4_training_window"
    )

    print(f"\n全部完成，结果目录：{output}")
    print(
        "误差线和阴影为标签种子间均值±样本标准差，"
        "不是95%置信区间。"
    )
    print(
        "Figure4(b)为AUC策略最后一次更新时的训练组成，"
        "不是整个测试期的平均占比。"
    )


if __name__ == "__main__":
    main()
