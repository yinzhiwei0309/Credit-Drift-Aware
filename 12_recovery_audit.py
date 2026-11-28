from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs/tables/revised"

SOURCES = [
    RESULTS / "20261122T073652_956331Z",
    RESULTS / "window8_delay8",
    RESULTS / "window32_delay8",
]

OUT = RESULTS / "recovery_audit"
OUT.mkdir(parents=True, exist_ok=True)

summary_parts = []
event_parts = []
bounds = []
coverage_rows = []

for source in SOURCES:
    config_file = source / "config.json"
    summary_file = source / "strategy_summary.csv"

    if not config_file.exists() or not summary_file.exists():
        print(f"跳过尚未完成或不存在的目录：{source}")
        continue

    config = json.loads(
        config_file.read_text(encoding="utf-8")
    )

    window = int(config["train_window"])
    shock_week = int(config["shock_week"])
    delay = 8

    weekly_file = source / "observed_weekly_counts.csv"
    weekly_counts = pd.read_csv(weekly_file)
    final_week = int(weekly_counts["week"].max())

    summary = pd.read_csv(summary_file)

    selected = summary.loc[
        (summary["label_delay"] == delay)
        & (summary["period"] == "full_test")
        & summary["scenario"].isin(
            ["semi_null", "semi_conditional"]
        )
    ].copy()

    selected["train_window"] = window
    selected["source_directory"] = str(source)
    summary_parts.append(selected)

    for (scenario, strategy), block in selected.groupby(
        ["scenario", "strategy"]
    ):
        coverage_rows.append({
            "train_window": window,
            "scenario": scenario,
            "strategy": strategy,
            "completed_label_seeds": block["seed"].nunique(),
            "expected_label_seeds": int(config["seeds"]),
        })

    # 完整新机制窗口的最早理论时点。
    # 训练窗口：[cutoff-window+1, cutoff]
    # 要使起点 >= shock_week：
    # cutoff >= shock_week+window-1
    first_all_post_cutoff = shock_week + window - 1
    first_all_post_update = first_all_post_cutoff + delay
    first_all_post_deployment = first_all_post_update + 1

    bounds.append({
        "train_window": window,
        "label_delay": delay,
        "shock_week": shock_week,
        "test_end_week": final_week,
        "latest_mature_week_at_test_end": final_week-delay,
        "earliest_all_post_training_cutoff": first_all_post_cutoff,
        "earliest_all_post_update_week": first_all_post_update,
        "earliest_all_post_deployment_week": first_all_post_deployment,
        "theoretically_deployable_within_test": (
            first_all_post_deployment <= final_week
        ),
        "note": (
            "Theoretical earliest time only; actual strategy "
            "update schedules may deploy later."
        ),
    })

    for seed in sorted(
        selected.loc[
            selected["scenario"] == "semi_conditional",
            "seed",
        ].unique()
    ):
        event_file = (
            source
            / f"semi_conditional_seed{int(seed)}_delay8"
            / "update_events.csv"
        )

        if not event_file.exists():
            raise FileNotFoundError(event_file)

        events = pd.read_csv(event_file)

        if events.empty:
            continue

        events["train_window"] = window
        events["seed"] = int(seed)

        # 冲击后申请周数量；与实际申请数占比区分。
        events["post_shock_training_weeks"] = np.maximum(
            0,
            events["training_end_week"]
            - np.maximum(
                events["training_start_week"],
                shock_week,
            )
            + 1,
        )

        events["post_shock_week_fraction"] = (
            events["post_shock_training_weeks"] / window
        )

        events["all_training_samples_post_shock"] = (
            events["training_start_week"] >= shock_week
        )

        events["post_shock_sample_percent"] = (
            events["post_shock_fraction"] * 100
        )

        event_parts.append(events)

if not summary_parts:
    raise SystemExit("没有找到可以分析的实验结果。")

summary = pd.concat(summary_parts, ignore_index=True)

coverage = pd.DataFrame(coverage_rows)
coverage.to_csv(
    OUT / "00_completion_check.csv",
    index=False,
    encoding="utf-8-sig",
)

incomplete = coverage.loc[
    coverage["completed_label_seeds"]
    != coverage["expected_label_seeds"]
]

if not incomplete.empty:
    print("\n注意：以下组合尚未完成全部标签种子：")
    print(incomplete.to_string(index=False))

summary.to_csv(
    OUT / "01_all_window_results.csv",
    index=False,
    encoding="utf-8-sig",
)

metric_columns = [
    "roc_auc",
    "average_precision",
    "brier",
    "retrain_count",
    "retrain_seconds",
    "alarm_week_count",
]

comparison = summary.groupby(
    ["scenario", "train_window", "strategy"]
)[metric_columns].agg(["mean", "std", "count"])

comparison.to_csv(
    OUT / "02_window_comparison.csv",
    encoding="utf-8-sig",
)

bounds = pd.DataFrame(bounds)
bounds.to_csv(
    OUT / "03_recovery_observation_bounds.csv",
    index=False,
    encoding="utf-8-sig",
)

if event_parts:
    events = pd.concat(event_parts, ignore_index=True)

    events.to_csv(
        OUT / "04_update_training_composition.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 每个种子的最后一次部署，避免将多次更新当成独立重复。
    last_updates = (
        events.sort_values(
            ["train_window", "strategy", "seed", "update_week"]
        )
        .groupby(
            ["train_window", "strategy", "seed"],
            as_index=False,
        )
        .tail(1)
    )

    last_updates.to_csv(
        OUT / "05_last_update_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    composition_summary = last_updates.groupby(
        ["train_window", "strategy"]
    ).agg(
        seeds_with_updates=("seed", "nunique"),
        last_update_week_mean=("update_week", "mean"),
        last_update_week_min=("update_week", "min"),
        last_update_week_max=("update_week", "max"),
        post_shock_sample_percent_mean=(
            "post_shock_sample_percent", "mean"
        ),
        post_shock_sample_percent_min=(
            "post_shock_sample_percent", "min"
        ),
        post_shock_sample_percent_max=(
            "post_shock_sample_percent", "max"
        ),
        all_post_shock_training_runs=(
            "all_training_samples_post_shock", "sum"
        ),
    )

    composition_summary.to_csv(
        OUT / "06_last_update_composition_summary.csv",
        encoding="utf-8-sig",
    )

    print("\n最后一次更新时的训练组成：")
    print(composition_summary.round(3).to_string())
    print(
        "\n注意：该表只包含发生过更新的种子；"
        "未更新数量请结合策略汇总表判断。"
    )

print("\n条件漂移：训练窗口比较")
print(
    comparison.loc["semi_conditional"].round(6).to_string()
)

print("\n观察期与完整新机制训练窗口的理论边界：")
print(bounds.to_string(index=False))

print(f"\n分析结果目录：{OUT}")
