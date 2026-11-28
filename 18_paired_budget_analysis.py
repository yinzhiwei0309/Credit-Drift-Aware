#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ["roc_auc", "average_precision", "brier"]

# 预先指定比较，不根据结果选择组合。
PAIRS = [
    ("auc_trigger", "fixed"),
    ("auc_trigger", "periodic_4"),
    ("auc_trigger", "periodic_8"),
    ("auc_trigger", "adwin_trigger"),
    ("adwin_trigger", "fixed"),
    ("adwin_trigger", "periodic_8"),
]

STRATEGIES = [
    "fixed", "periodic_4", "periodic_8",
    "brier_trigger", "auc_trigger", "adwin_trigger",
]


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def paired_seed_analysis(summary, output, repetitions, rng):
    difference_rows = []
    interval_rows = []
    budget_rows = []

    for scenario in ["semi_conditional", "semi_null"]:
        block = summary.loc[
            summary["scenario"].eq(scenario)
        ]

        for first, second in PAIRS:
            a = block.loc[
                block["strategy"].eq(first)
            ].set_index("seed").sort_index()

            b = block.loc[
                block["strategy"].eq(second)
            ].set_index("seed").sort_index()

            if not a.index.equals(b.index):
                raise ValueError(
                    f"{scenario}: {first}/{second}种子不匹配。"
                )

            if len(a) != 20:
                raise ValueError(
                    f"{scenario}: 需要20个配对种子，实际{len(a)}。"
                )

            # 同一种子配对，重采样的是配对差值。
            differences = (
                a[METRICS].to_numpy(dtype=float)
                - b[METRICS].to_numpy(dtype=float)
            )

            indices = rng.integers(
                0, len(a),
                size=(repetitions, len(a)),
            )
            bootstrap_means = differences[indices].mean(axis=1)

            for i, seed in enumerate(a.index):
                row = {
                    "scenario": scenario,
                    "seed": int(seed),
                    "first": first,
                    "second": second,
                    "first_updates": int(a.loc[seed, "retrain_count"]),
                    "second_updates": int(b.loc[seed, "retrain_count"]),
                }

                for j, metric in enumerate(METRICS):
                    row[f"delta_{metric}"] = differences[i, j]

                difference_rows.append(row)

            for j, metric in enumerate(METRICS):
                lower, upper = np.quantile(
                    bootstrap_means[:, j], [0.025, 0.975]
                )

                interval_rows.append({
                    "scenario": scenario,
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "n_paired_seeds": len(a),
                    "mean_first": float(a[metric].mean()),
                    "mean_second": float(b[metric].mean()),
                    "mean_delta": float(differences[:, j].mean()),
                    "delta_sample_sd": float(
                        differences[:, j].std(ddof=1)
                    ),
                    "ci95_lower": float(lower),
                    "ci95_upper": float(upper),
                    "first_mean_updates": float(
                        a["retrain_count"].mean()
                    ),
                    "second_mean_updates": float(
                        b["retrain_count"].mean()
                    ),
                    "bootstrap_repetitions": repetitions,
                    "interpretation": (
                        "Conditional on fixed observed features "
                        "and specified synthetic mechanism."
                    ),
                })

        # 只核验预先指定的AUC触发与八周周期比较。
        # 不挑选“恰好更新两次”的ADWIN种子。
        a = block.loc[
            block["strategy"].eq("auc_trigger")
        ].set_index("seed").sort_index()

        b = block.loc[
            block["strategy"].eq("periodic_8")
        ].set_index("seed").sort_index()

        for seed in a.index:
            na = int(a.loc[seed, "retrain_count"])
            nb = int(b.loc[seed, "retrain_count"])

            budget_rows.append({
                "scenario": scenario,
                "seed": int(seed),
                "auc_trigger_updates": na,
                "periodic_8_updates": nb,
                "both_exactly_two": na == 2 and nb == 2,
            })

    intervals = pd.DataFrame(interval_rows)
    budget = pd.DataFrame(budget_rows)

    save_csv(
        pd.DataFrame(difference_rows),
        output / "paired_seed_differences.csv",
    )
    save_csv(
        intervals,
        output / "paired_seed_ci.csv",
    )
    save_csv(
        budget,
        output / "update_count_checks.csv",
    )

    # 只有全部种子均满足两次更新，才输出此场景的等次数结果。
    matched = []

    for scenario, group in budget.groupby("scenario"):
        if not group["both_exactly_two"].all():
            print(
                f"{scenario}：未在全部种子中满足双方各更新两次，"
                "不列为两次更新预算比较。",
                flush=True,
            )
            continue

        selected = intervals.loc[
            intervals["scenario"].eq(scenario)
            & intervals["first"].eq("auc_trigger")
            & intervals["second"].eq("periodic_8")
        ].copy()

        selected["updates_per_strategy"] = 2
        selected["budget_interpretation"] = (
            "Post hoc comparison with equal realized update counts; "
            "not a prospectively imposed update cap."
        )
        matched.append(selected)

    if matched:
        save_csv(
            pd.concat(matched, ignore_index=True),
            output / "equal_two_update_comparison.csv",
        )

    return intervals


class WeightedProfile:
    """预排序后计算按周加权的池化AUC、AP和Brier。"""

    def __init__(self, y, probabilities, week_index, n_weeks):
        order = np.argsort(
            -probabilities, kind="mergesort"
        )

        sorted_p = probabilities[order]

        # 同分预测作为一个阈值组，正确处理AUC/AP中的并列值。
        self.starts = np.r_[
            0,
            np.flatnonzero(
                sorted_p[1:] != sorted_p[:-1]
            ) + 1,
        ]

        self.sorted_y = y[order].astype(float)
        self.sorted_week = week_index[order]

        self.applications = np.bincount(
            week_index,
            minlength=n_weeks,
        ).astype(float)

        self.losses = np.bincount(
            week_index,
            weights=(y - probabilities) ** 2,
            minlength=n_weeks,
        )

    def metrics(self, week_weights):
        weights = week_weights[self.sorted_week]

        positives = np.add.reduceat(
            weights * self.sorted_y,
            self.starts,
        )
        negatives = np.add.reduceat(
            weights * (1.0 - self.sorted_y),
            self.starts,
        )

        positive_total = positives.sum()
        negative_total = negatives.sum()

        if positive_total <= 0 or negative_total <= 0:
            return np.full(3, np.nan)

        tp = np.cumsum(positives)
        fp = np.cumsum(negatives)

        auc = np.sum(
            negatives * (tp - positives / 2.0)
        ) / (positive_total * negative_total)

        precision = np.divide(
            tp,
            tp + fp,
            out=np.zeros_like(tp),
            where=(tp + fp) > 0,
        )

        ap = np.sum(
            positives * precision
        ) / positive_total

        denominator = float(
            week_weights @ self.applications
        )
        brier = float(
            week_weights @ self.losses
        ) / denominator

        return np.array([auc, ap, brier])


def observed_block_analysis(
    result_root,
    summary,
    output,
    repetitions,
    block_length,
    rng,
):
    path = (
        result_root
        / "observed_seed42_delay8"
        / "predictions.parquet"
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"缺少逐申请预测文件：{path}"
        )

    data = pd.read_parquet(path)

    required = {"case_id", "week", "target", *STRATEGIES}

    if not required.issubset(data.columns):
        raise ValueError(
            f"预测文件缺少列：{sorted(required-set(data.columns))}"
        )

    if data["case_id"].duplicated().any():
        raise ValueError("预测文件中case_id重复。")

    if not data["target"].isin([0, 1]).all():
        raise ValueError("target不是完整的0/1标签。")

    weeks = np.sort(data["week"].unique())

    if not np.array_equal(weeks, np.arange(73, 92)):
        raise ValueError(f"测试周不符合73—91：{weeks}")

    y = data["target"].to_numpy(dtype=float)

    if len(y) != 203345 or int(y.sum()) != 4449:
        raise ValueError(
            "测试申请数或违约数与原真实标签实验不一致。"
        )

    n_weeks = len(weeks)

    if not 1 <= block_length <= n_weeks:
        raise ValueError("区块长度超出范围。")

    week_index = np.searchsorted(
        weeks, data["week"].to_numpy()
    )

    # 完全相同的预测共用一个计算对象，避免重复计算。
    cache = {}
    profiles = {}
    point = {}

    observed_summary = summary.loc[
        summary["scenario"].eq("observed")
    ].set_index("strategy")

    for strategy in STRATEGIES:
        probabilities = data[strategy].to_numpy(dtype=float)

        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError(
                f"{strategy}预测缺失或超出[0,1]。"
            )

        key = hashlib.sha256(
            probabilities.tobytes()
        ).hexdigest()

        if key not in cache:
            cache[key] = WeightedProfile(
                y, probabilities, week_index, n_weeks
            )

        profiles[strategy] = key
        point[strategy] = cache[key].metrics(
            np.ones(n_weeks)
        )

        expected = observed_summary.loc[
            strategy, METRICS
        ].to_numpy(dtype=float)

        if not np.allclose(
            point[strategy],
            expected,
            rtol=0,
            atol=2e-6,
        ):
            raise ValueError(
                f"{strategy}逐申请指标与汇总表不一致："
                f"{point[strategy]} vs {expected}"
            )

    samples = {
        key: np.empty((repetitions, 3))
        for key in cache
    }

    blocks_needed = int(
        np.ceil(n_weeks / block_length)
    )

    for repetition in range(repetitions):
        starts = rng.integers(
            0,
            n_weeks - block_length + 1,
            size=blocks_needed,
        )

        sampled_weeks = np.concatenate([
            np.arange(start, start + block_length)
            for start in starts
        ])[:n_weeks]

        weights = np.bincount(
            sampled_weeks,
            minlength=n_weeks,
        ).astype(float)

        # 所有策略使用相同的重采样周。
        for key, profile in cache.items():
            samples[key][repetition] = profile.metrics(weights)

        if (repetition + 1) % 100 == 0:
            print(
                f"真实标签区块重采样："
                f"{repetition+1}/{repetitions}",
                flush=True,
            )

    rows = []

    for first, second in PAIRS:
        differences = (
            samples[profiles[first]]
            - samples[profiles[second]]
        )
        delta = point[first] - point[second]

        for j, metric in enumerate(METRICS):
            values = differences[:, j]
            values = values[np.isfinite(values)]

            if len(values) < 0.95 * repetitions:
                raise ValueError("有效重采样次数不足。")

            lower, upper = np.quantile(
                values, [0.025, 0.975]
            )

            rows.append({
                "scenario": "observed",
                "first": first,
                "second": second,
                "metric": metric,
                "point_delta": float(delta[j]),
                "ci95_lower": float(lower),
                "ci95_upper": float(upper),
                "block_length_weeks": block_length,
                "test_weeks": n_weeks,
                "valid_repetitions": len(values),
                "interpretation": (
                    "Moving-block bootstrap of stored predictions; "
                    "models are not refitted; only 19 observed weeks."
                ),
            })

    result = pd.DataFrame(rows)

    save_csv(
        result,
        output / "observed_block_bootstrap_ci.csv",
    )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--seed-bootstrap", type=int, default=10000)
    parser.add_argument("--week-bootstrap", type=int, default=1000)
    parser.add_argument("--block-length", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=20261127)

    args = parser.parse_args()

    if min(
        args.seed_bootstrap,
        args.week_bootstrap,
    ) < 100:
        parser.error("重采样次数至少为100。")

    result_root = args.results.resolve()
    source = result_root / "strategy_summary.csv"

    if not source.is_file():
        raise FileNotFoundError(source)

    summary = pd.read_csv(source)

    summary = summary.loc[
        summary["period"].eq("full_test")
        & summary["label_delay"].eq(8)
    ].copy()

    if summary.duplicated(
        ["scenario", "seed", "strategy"]
    ).any():
        raise ValueError("汇总表存在重复配置。")

    for scenario, expected_seeds in [
        ("observed", {42}),
        ("semi_conditional", set(range(42, 62))),
        ("semi_null", set(range(42, 62))),
    ]:
        block = summary.loc[
            summary["scenario"].eq(scenario)
        ]

        for strategy in STRATEGIES:
            actual = set(
                block.loc[
                    block["strategy"].eq(strategy), "seed"
                ].astype(int)
            )

            if actual != expected_seeds:
                raise ValueError(
                    f"{scenario}/{strategy}种子不完整：{actual}"
                )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = result_root / f"paired_budget_analysis_{stamp}"
    output.mkdir(parents=True, exist_ok=False)

    seed_rng, week_rng = [
        np.random.default_rng(seed)
        for seed in np.random.SeedSequence(
            args.random_seed
        ).spawn(2)
    ]

    seed_intervals = paired_seed_analysis(
        summary, output, args.seed_bootstrap, seed_rng
    )

    observed_intervals = observed_block_analysis(
        result_root,
        summary,
        output,
        args.week_bootstrap,
        args.block_length,
        week_rng,
    )

    protocol = {
        "source_summary": str(source),
        "source_summary_sha256": hashlib.sha256(
            source.read_bytes()
        ).hexdigest(),
        "seed_bootstrap": args.seed_bootstrap,
        "week_bootstrap": args.week_bootstrap,
        "block_length_weeks": args.block_length,
        "random_seed": args.random_seed,
        "comparisons": PAIRS,
        "difference_direction": "first minus second",
        "better_direction": {
            "roc_auc": "positive",
            "average_precision": "positive",
            "brier": "negative",
        },
        "limitations": [
            "Synthetic intervals describe label-generation variability.",
            "Observed block bootstrap uses only 19 weeks.",
            "Models and updating decisions are not rerun inside bootstrap.",
            "Intervals are exploratory and not multiplicity-adjusted.",
            "Equal realized update counts do not isolate timing causally.",
            "No ADWIN parameters are modified.",
        ],
    }

    (output / "analysis_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n条件漂移：AUC触发与其他策略的配对区间")
    selected = seed_intervals.loc[
        seed_intervals["scenario"].eq("semi_conditional")
        & seed_intervals["first"].eq("auc_trigger")
    ]

    print(selected[[
        "first", "second", "metric",
        "mean_delta", "ci95_lower", "ci95_upper",
    ]].to_string(index=False))

    print("\n真实标签：配对区块区间")
    print(observed_intervals[[
        "first", "second", "metric",
        "point_delta", "ci95_lower", "ci95_upper",
    ]].to_string(index=False))

    print(f"\n分析完成：{output}")


if __name__ == "__main__":
    main()
