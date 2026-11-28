from pathlib import Path
import argparse
import importlib.util
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


S = [
    "fixed", "periodic_4", "periodic_8",
    "brier_trigger", "auc_trigger",
]

LABEL = dict(zip(S, [
    "Fixed", "Periodic-4", "Periodic-8",
    "Brier-triggered", "AUC-triggered",
]))

COLOR = dict(zip(S, [
    "#6B7280", "#32769A", "#478D80",
    "#CB9540", "#7953A2",
]))

MARK = dict(zip(S, ["o", "s", "^", "D", "P"]))
LINE = dict(zip(S, ["--", "-", "-.", ":", "-"]))


def load_helper():
    path = Path(__file__).with_name("13_plot_results.py")

    if not path.exists():
        raise SystemExit(
            "请保留scripts/13_plot_results.py，"
            "新版需要调用其中的数据检查和字体函数。"
        )

    spec = importlib.util.spec_from_file_location(
        "original_plot", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def style(ax, letter):
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)

    for edge in ["left", "bottom"]:
        ax.spines[edge].set_color("#A3A7AD")
        ax.spines[edge].set_linewidth(0.8)

    ax.tick_params(
        length=4, width=0.8,
        color="#A3A7AD", pad=6,
    )
    ax.set_axisbelow(True)
    ax.grid(
        axis="y", color="#E7E9ED",
        linewidth=0.7,
    )
    ax.text(
        -0.09, 1.055, letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        color="#20242B",
    )


def save(fig, out, name):
    for extension in ["pdf", "svg", "png"]:
        fig.savefig(
            out / f"{name}.{extension}",
            dpi=600,
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(fig)
    print("已保存：", out / name, flush=True)


def legend_handles():
    return [
        Line2D(
            [], [],
            color=COLOR[s],
            marker=MARK[s],
            linestyle=LINE[s],
            linewidth=1.7,
            markersize=6,
            label=LABEL[s],
        )
        for s in S
    ]


def points(
    ax, data, xcol, levels,
    metric, ylabel, letter,
):
    # 水平抖动仅用于分开显示散点，不改变任何结果值。
    rng = np.random.default_rng(20261123)

    for i, strategy in enumerate(S):
        for j, level in enumerate(levels):
            y = data.loc[
                (data["strategy"] == strategy)
                & (data[xcol] == level),
                metric,
            ].to_numpy()

            if len(y) == 0 or not np.isfinite(y).all():
                raise ValueError(
                    "绘图数据缺失或包含非有限值。"
                )

            x = j + (i - 2) * 0.11

            ax.scatter(
                x + rng.uniform(-0.022, 0.022, len(y)),
                y,
                s=13,
                color=COLOR[strategy],
                alpha=0.23,
                linewidths=0,
                zorder=2,
            )

            sd = y.std(ddof=1) if len(y) > 1 else 0.0

            ax.errorbar(
                x, y.mean(),
                yerr=sd,
                color=COLOR[strategy],
                marker=MARK[strategy],
                markersize=7,
                capsize=3.5,
                elinewidth=1.6,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=4,
            )

    ax.set_xticks(
        range(len(levels)),
        [str(x) for x in levels],
    )
    ax.set_xlim(-0.48, len(levels) - 0.52)
    ax.set_ylabel(ylabel)
    style(ax, letter)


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
    helper = load_helper()

    # 兼容前面提供的两种13号脚本版本。
    font_setup = (
        getattr(helper, "configure_font", None)
        or getattr(helper, "setup_font")
    )
    read_summary = (
        getattr(helper, "read_summary", None)
        or getattr(helper, "check_summary")
    )

    font_setup(args.root, args.font)

    plt.rcParams.update({
        "text.color": "#20242B",
        "axes.labelcolor": "#20242B",
        "xtick.color": "#424853",
        "ytick.color": "#424853",
        "legend.frameon": False,
        "axes.unicode_minus": True,
    })

    base = args.root / "outputs/tables/revised"

    main_dir = args.main or (
        base / "20261122T073652_956331Z"
    )

    directories = {
        8: args.window8 or base / "window8_delay8",
        16: main_dir,
        32: args.window32 or base / "window32_delay8",
    }

    data = {}
    configs = {}

    generator = json.loads(
        (
            main_dir / "synthetic_generator.json"
        ).read_text(encoding="utf-8")
    )

    for window, folder in directories.items():
        data[window], configs[window] = read_summary(
            folder, window, args.expected_seeds
        )

        other_generator = json.loads(
            (
                folder / "synthetic_generator.json"
            ).read_text(encoding="utf-8")
        )

        if other_generator != generator:
            raise ValueError(
                "训练窗口实验使用了不同标签生成机制。"
            )

    for config in configs.values():
        for key in [
            "validation_start", "test_start",
            "shock_week", "monitor_window",
            "trees", "min_apps", "min_defaults",
        ]:
            if config[key] != configs[16][key]:
                raise ValueError(
                    f"回放设置不一致：{key}"
                )

    output = (
        args.root
        / "outputs/figures/revised_polished"
    )
    output.mkdir(parents=True, exist_ok=True)

    weekly_parts = []

    for seed in range(
        42, 42 + args.expected_seeds
    ):
        path = (
            main_dir
            / f"semi_conditional_seed{seed}_delay8"
            / "weekly_timeline.csv"
        )

        block = pd.read_csv(path)
        block["seed"] = seed

        if (
            block.duplicated(
                ["week", "strategy"]
            ).any()
            or set(block["strategy"]) != set(S)
        ):
            raise ValueError(
                f"周记录重复或策略缺失：{path}"
            )

        weekly_parts.append(block)

    weekly = pd.concat(
        weekly_parts, ignore_index=True
    )

    weeks = sorted(weekly["week"].unique())

    for _, block in weekly.groupby(
        ["seed", "strategy"]
    ):
        if sorted(block["week"].tolist()) != weeks:
            raise ValueError("各组评价周不一致。")

    weekly["auc_margin"] = (
        weekly["monitor_auc"]
        - weekly["auc_threshold"]
    )
    weekly["brier_margin"] = (
        weekly["monitor_brier"]
        - weekly["brier_threshold"]
    )

    shock = int(configs[16]["shock_week"])

    weekly.to_csv(
        output / "Figure2_weekly_source.csv",
        index=False,
    )

    # =================================================
    # Figure 2：逐周性能、监测和部署时间轴
    # =================================================
    fig = plt.figure(
        figsize=(13.6, 12.2),
        layout="constrained",
    )

    grid = fig.add_gridspec(
        3, 2,
        height_ratios=[1.35, 1, 0.82],
        hspace=0.09,
        wspace=0.08,
    )

    ax = fig.add_subplot(grid[0, :])

    for strategy in S:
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

        ax.fill_between(
            x,
            np.clip(mean - sd, 0, 1),
            np.clip(mean + sd, 0, 1),
            color=COLOR[strategy],
            alpha=0.065,
        )

        ax.plot(
            x, mean,
            color=COLOR[strategy],
            linestyle=LINE[strategy],
            marker=MARK[strategy],
            markersize=4.5,
            linewidth=(
                2.5
                if strategy == "auc_trigger"
                else 1.6
            ),
            markevery=2,
            zorder=(
                5
                if strategy == "auc_trigger"
                else 3
            ),
        )

    ax.axvline(
        shock,
        color="#9399A2",
        linestyle=":",
        linewidth=1.2,
    )
    ax.set_xticks(weeks[::2])
    ax.set_ylabel("Weekly ROC-AUC")
    ax.set_xlabel("Application week")
    style(ax, "(a)")

    ax.legend(
        handles=legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        ncol=5,
        handlelength=2,
        columnspacing=1.15,
    )

    panels = [
        (
            grid[1, 0],
            "auc_trigger",
            "auc_margin",
            "Monitored AUC minus threshold",
            "(b)",
        ),
        (
            grid[1, 1],
            "brier_trigger",
            "brier_margin",
            "Monitored Brier minus threshold",
            "(c)",
        ),
    ]

    for position, strategy, column, ylabel, letter in panels:
        ax = fig.add_subplot(position)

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

        ax.fill_between(
            x, mean - sd, mean + sd,
            color=COLOR[strategy],
            alpha=0.14,
        )
        ax.plot(
            x, mean,
            color=COLOR[strategy],
            marker=MARK[strategy],
            markersize=5,
            linewidth=2,
        )
        ax.axhline(
            0,
            color="#535B65",
            linestyle="--",
            linewidth=1,
        )
        ax.axvline(
            shock,
            color="#9399A2",
            linestyle=":",
            linewidth=1,
        )

        ax.set_xticks(weeks[::3])
        ax.set_xlabel("Calendar week")
        ax.set_ylabel(ylabel)
        style(ax, letter)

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

    frequency = (
        deployment
        .groupby(
            ["strategy", "deployment_week"]
        )["updated"]
        .mean()
        .reset_index()
    )

    frequency = frequency.loc[
        (frequency["updated"] > 0)
        & frequency["deployment_week"].isin(weeks)
    ]

    frequency.to_csv(
        output / "Figure2_deployment_source.csv",
        index=False,
    )

    ax = fig.add_subplot(grid[2, :])

    for i, strategy in enumerate(S):
        ax.hlines(
            i, weeks[0], weeks[-1],
            color="#E8EAEF",
            linewidth=1.3,
        )

        block = frequency.loc[
            frequency["strategy"] == strategy
        ]

        ax.scatter(
            block["deployment_week"],
            np.full(len(block), i),
            s=160 * block["updated"],
            color=COLOR[strategy],
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )

    ax.set_yticks(
        range(5), [LABEL[s] for s in S]
    )
    ax.set_ylim(4.6, -0.6)
    ax.set_xlim(weeks[0] - 0.5, weeks[-1] + 0.5)
    ax.set_xticks(weeks[::2])
    ax.set_xlabel("Deployment week")
    style(ax, "(d)")
    ax.grid(False)

    size_handles = [
        Line2D(
            [], [],
            linestyle="",
            marker="o",
            color="#8B919A",
            markersize=np.sqrt(160 * fraction),
            label=f"{int(100 * fraction)}%",
        )
        for fraction in [0.25, 0.5, 1.0]
    ]

    ax.legend(
        handles=size_handles,
        title="Label seeds deploying an update",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=3,
        title_fontsize=14,
    )

    save(
        fig, output,
        "Figure2_monitoring_polished",
    )

    # =================================================
    # Figure 3：标签延迟，散点＋均值±标准差
    # =================================================
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13.6, 5.8),
        layout="constrained",
    )

    points(
        axes[0], data[16],
        "label_delay", [0, 4, 8],
        "roc_auc", "Full-test ROC-AUC", "(a)",
    )

    points(
        axes[1], data[16],
        "label_delay", [0, 4, 8],
        "retrain_count", "Retraining count", "(b)",
    )

    for ax in axes:
        ax.set_xlabel("Label delay (weeks)")

    axes[1].set_ylim(-0.3, 4.6)
    axes[1].set_yticks(range(5))

    fig.legend(
        handles=legend_handles(),
        loc="outside lower center",
        ncol=5,
        columnspacing=1.1,
    )

    data[16].to_csv(
        output / "Figure3_seed_source.csv",
        index=False,
    )

    save(
        fig, output,
        "Figure3_label_delay_polished",
    )

    # =================================================
    # Figure 4：窗口性能与训练组成
    # =================================================
    window_data = pd.concat(
        [
            block.loc[
                block["label_delay"] == 8
            ]
            for block in data.values()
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
                    "没有AUC更新记录，"
                    "不能把未定义的训练组成当成0。"
                )

            row = events.iloc[-1]

            composition_rows.append({
                "train_window": window,
                "seed": seed,
                "share": (
                    100
                    * float(row["post_shock_fraction"])
                ),
                "update_week": int(row["update_week"]),
            })

    composition = pd.DataFrame(composition_rows)

    composition.to_csv(
        output / "Figure4_composition_source.csv",
        index=False,
    )
    window_data.to_csv(
        output / "Figure4_seed_source.csv",
        index=False,
    )

    shares = (
        composition
        .groupby("train_window")["share"]
        .agg(["mean", "std"])
        .reindex([8, 16, 32])
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13.6, 5.8),
        layout="constrained",
    )

    points(
        axes[0], window_data,
        "train_window", [8, 16, 32],
        "roc_auc", "Full-test ROC-AUC", "(a)",
    )
    axes[0].set_xlabel("Training window (weeks)")

    ax = axes[1]
    positions = np.arange(3)
    share = shares["mean"].to_numpy()

    ax.barh(
        positions, share,
        color=COLOR["auc_trigger"],
        height=0.46,
        label="Post-shock",
    )

    ax.barh(
        positions, 100 - share,
        left=share,
        color="#E6E8ED",
        height=0.46,
        label="Pre-shock",
    )

    if (shares["std"].fillna(0) > 1e-8).any():
        ax.errorbar(
            share, positions,
            xerr=shares["std"].fillna(0),
            fmt="none",
            ecolor="#353B43",
            capsize=3,
        )

    for i, value in enumerate(share):
        inside = value >= 23

        ax.text(
            value / 2 if inside else value + 2,
            i,
            f"{value:.2f}%",
            va="center",
            ha="center" if inside else "left",
            color=(
                "white"
                if inside
                else COLOR["auc_trigger"]
            ),
            fontsize=14,
        )

    ax.set_yticks(positions, ["8", "16", "32"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(
        "Training samples at final AUC update (%)"
    )
    ax.set_ylabel("Training window (weeks)")
    style(ax, "(b)")
    ax.grid(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=2,
    )

    fig.legend(
        handles=legend_handles(),
        loc="outside lower center",
        ncol=5,
        columnspacing=1.1,
    )

    save(
        fig, output,
        "Figure4_training_window_polished",
    )

    print("\n输出目录：", output)
    print("小散点：各标签种子结果。")
    print("大标记及误差线：均值±样本标准差。")
    print(
        "Figure4(b)：AUC策略最后一次更新时的训练组成。"
    )


if __name__ == "__main__":
    main()
