#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
修订实验：
1. 原始标签时间回放。
2. 半合成无条件机制变化对照。
3. 半合成条件概念漂移。
4. 五种更新策略。
5. 0、4、8周标签延迟。
6. 严格执行：本周预测 -> 周末获得成熟标签 -> 更新后次周部署。

注意：
- 半合成标签与真实标签分别报告。
- 半合成场景不使用被比较模型的预测分数修改标签。
- 测试开始前统一初始化模型，并重新积累测试监测记录。
- 19周测试期不能证明长期恢复能力。
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score


STRATEGIES = (
    "fixed",
    "periodic_4",
    "periodic_8",
    "brier_trigger",
    "auc_trigger",
)

BASE_COLUMNS = [
    "case_id",
    "date_decision",
    "WEEK_NUM",
    "target",
]

MODEL_SEED = 42


def evaluate(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if len(actual) == 0:
        raise ValueError("评价样本为空。")

    if not np.isfinite(predicted).all():
        raise ValueError("评价预测包含缺失或非有限值。")

    two_classes = np.unique(actual).size == 2

    return {
        "applications": int(len(actual)),
        "defaults": int(actual.sum()),
        "default_rate": float(actual.mean()),
        "mean_predicted_risk": float(predicted.mean()),
        "calibration_gap": float(predicted.mean() - actual.mean()),
        "roc_auc": (
            float(roc_auc_score(actual, predicted))
            if two_classes else np.nan
        ),
        "average_precision": (
            float(average_precision_score(actual, predicted))
            if two_classes else np.nan
        ),
        "brier": float(np.mean((actual - predicted) ** 2)),
    }


def load_data(root):
    folder = root / "data/raw/parquet_files/train"

    base_file = folder / "train_base.parquet"
    static_files = [
        folder / "train_static_0_0.parquet",
        folder / "train_static_0_1.parquet",
    ]

    for path in [base_file, *static_files]:
        if not path.exists():
            raise FileNotFoundError(f"找不到数据文件：{path}")

    base = pd.read_parquet(base_file, columns=BASE_COLUMNS)

    if base[BASE_COLUMNS].isna().any().any():
        raise ValueError("主表关键字段存在缺失。")

    if base["case_id"].duplicated().any():
        raise ValueError("主表 case_id 重复。")

    if not base["target"].isin([0, 1]).all():
        raise ValueError("target 必须为0或1。")

    schemas = [pq.read_schema(path) for path in static_files]

    features = [
        field.name
        for field in schemas[0]
        if field.name in schemas[1].names
        and field.name not in {*BASE_COLUMNS, "MONTH"}
        and all(
            pa.types.is_integer(schema.field(field.name).type)
            or pa.types.is_floating(schema.field(field.name).type)
            or pa.types.is_boolean(schema.field(field.name).type)
            for schema in schemas
        )
    ]

    if not features:
        raise ValueError("没有找到公共数值或布尔特征。")

    parts = []

    for path in static_files:
        part = pd.read_parquet(
            path,
            columns=["case_id", *features],
        )

        for feature in features:
            part[feature] = pd.to_numeric(
                part[feature],
                errors="raise",
            ).astype("float32")

        parts.append(part)

    static = pd.concat(parts, ignore_index=True)
    del parts

    if static["case_id"].isna().any():
        raise ValueError("静态表 case_id 存在缺失。")

    if static["case_id"].duplicated().any():
        raise ValueError("静态表 case_id 重复。")

    unmatched = int(
        (~base["case_id"].isin(static["case_id"])).sum()
    )

    if unmatched:
        raise ValueError(
            f"有 {unmatched} 条申请未匹配静态特征，请先检查。"
        )

    data = base.merge(
        static,
        on="case_id",
        how="left",
        validate="one_to_one",
    )

    del base, static

    if not np.equal(
        data["WEEK_NUM"],
        np.floor(data["WEEK_NUM"]),
    ).all():
        raise ValueError("WEEK_NUM 包含非整数。")

    data["WEEK_NUM"] = data["WEEK_NUM"].astype(int)

    data.sort_values(
        ["WEEK_NUM", "case_id"],
        inplace=True,
        ignore_index=True,
    )

    X = data[features].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return data, X, features


def fit_model(X, y, weeks, cutoff, window, trees):
    train_mask = (
        (weeks > cutoff - window)
        & (weeks <= cutoff)
    )

    expected_weeks = set(
        range(cutoff - window + 1, cutoff + 1)
    )

    actual_weeks = set(
        weeks[train_mask].astype(int).tolist()
    )

    if expected_weeks - actual_weeks:
        raise ValueError(
            f"训练窗口 {cutoff-window+1}—{cutoff} 存在缺失周。"
        )

    if np.unique(y[train_mask]).size != 2:
        raise ValueError(
            f"截至第{cutoff}周的训练窗口缺少正类或负类。"
        )

    model = lgb.LGBMClassifier(
        n_estimators=trees,
        learning_rate=0.05,
        num_leaves=31,
        random_state=MODEL_SEED,
        n_jobs=4,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )

    start = perf_counter()
    model.fit(X.loc[train_mask], y[train_mask])
    seconds = perf_counter() - start

    return model, seconds


def monitor_eligible(actual, args):
    defaults = int(actual.sum())
    nondefaults = len(actual) - defaults

    return (
        len(actual) >= args.min_apps
        and defaults >= args.min_defaults
        and nondefaults >= args.min_defaults
    )


def build_synthetic_generator(
    X,
    observed_y,
    weeks,
    validation_start,
):
    # 对默认0/4/8周延迟均位于验证开始前可用的信息范围。
    reference = weeks < validation_start - 8

    if not reference.any():
        raise ValueError("构造半合成机制所需历史数据不足。")

    chosen = []
    medians = []
    scales = []

    # 特征筛选只看验证前数据的缺失率和变异程度。
    # 按名称排序，使选择过程固定且可复现。
    for feature in sorted(X.columns):
        values = X.loc[reference, feature].to_numpy(
            dtype=float
        )

        finite = values[np.isfinite(values)]

        if len(finite) < 0.8 * len(values):
            continue

        if np.unique(finite).size < 10:
            continue

        median = float(np.median(finite))
        scale = float(np.std(finite))

        if not np.isfinite(scale) or scale <= 1e-8:
            continue

        chosen.append(feature)
        medians.append(median)
        scales.append(scale)

        if len(chosen) == 12:
            break

    if len(chosen) < 4:
        raise ValueError(
            "可用连续特征少于4个，无法构造当前半合成机制。"
        )

    z = X[chosen].to_numpy(dtype=float, copy=True)

    for j in range(len(chosen)):
        column = z[:, j]
        column = np.where(
            np.isfinite(column),
            column,
            medians[j],
        )

        z[:, j] = np.clip(
            (column - medians[j]) / scales[j],
            -4,
            4,
        )

    # 系数独立于全部被比较模型的预测。
    coefficient_rng = np.random.default_rng(314159)

    beta_before = (
        coefficient_rng.choice(
            [-1.0, 1.0],
            size=len(chosen),
        )
        * 1.5
        / np.sqrt(len(chosen))
    )

    beta_after = beta_before.copy()

    changed_count = max(2, len(chosen) // 2)
    beta_after[:changed_count] *= -1

    score_before = z @ beta_before
    score_after = z @ beta_after

    reference_rate = float(
        np.clip(
            observed_y[reference].mean(),
            0.005,
            0.20,
        )
    )

    # 只在验证前参考特征分布上匹配期望违约率。
    # 不使用测试标签，也不强制每周违约数量固定。
    intercept_before = float(
        brentq(
            lambda a: (
                expit(a + score_before[reference]).mean()
                - reference_rate
            ),
            -60,
            60,
        )
    )

    intercept_after = float(
        brentq(
            lambda a: (
                expit(a + score_after[reference]).mean()
                - reference_rate
            ),
            -60,
            60,
        )
    )

    probability_before = expit(
        intercept_before + score_before
    )

    probability_after = expit(
        intercept_after + score_after
    )

    specification = {
        "reference_end_exclusive": int(
            validation_start - 8
        ),
        "features": chosen,
        "medians": medians,
        "scales": scales,
        "beta_before": beta_before.tolist(),
        "beta_after": beta_after.tolist(),
        "intercept_before": intercept_before,
        "intercept_after": intercept_after,
        "reference_prevalence": reference_rate,
        "changed_coefficient_count": changed_count,
        "coefficient_seed": 314159,
        "note": (
            "Semi-synthetic coefficient-change experiment. "
            "No evaluated model scores are used. "
            "Actual weekly prevalence is not fixed."
        ),
    }

    return (
        probability_before,
        probability_after,
        specification,
    )


def calibrate_thresholds(
    X,
    y,
    weeks,
    week_slices,
    args,
    delay,
):
    # 验证首周开始时，只能获得截至前一周末成熟的标签。
    cutoff = args.validation_start - delay - 1

    initial_model, _ = fit_model(
        X,
        y,
        weeks,
        cutoff,
        args.train_window,
        args.trees,
    )

    validation_predictions = {}
    validation_rows = []

    for calendar_week in range(
        args.validation_start,
        args.test_start,
    ):
        rows = week_slices[calendar_week]

        validation_predictions[calendar_week] = (
            initial_model.predict_proba(
                X.iloc[rows]
            )[:, 1]
        )

        latest_mature = calendar_week - delay

        cohort_weeks = list(
            range(
                latest_mature - args.monitor_window + 1,
                latest_mature + 1,
            )
        )

        if not all(
            week in validation_predictions
            for week in cohort_weeks
        ):
            continue

        actual = np.concatenate(
            [y[week_slices[w]] for w in cohort_weeks]
        )

        if not monitor_eligible(actual, args):
            continue

        predicted = np.concatenate(
            [
                validation_predictions[w]
                for w in cohort_weeks
            ]
        )

        validation_rows.append({
            "calendar_week": calendar_week,
            "cohort_start": cohort_weeks[0],
            "cohort_end": latest_mature,
            **evaluate(actual, predicted),
        })

    validation_table = pd.DataFrame(validation_rows)

    if len(validation_table) < 8:
        raise ValueError(
            f"有效验证窗口只有{len(validation_table)}个，"
            "少于8个，请检查时间划分与最小样本要求。"
        )

    thresholds = {
        "brier": float(
            validation_table["brier"].quantile(0.95)
        ),
        "auc": float(
            validation_table["roc_auc"].quantile(0.05)
        ),
        "eligible_validation_windows": int(
            len(validation_table)
        ),
    }

    return thresholds, validation_table


def replay(
    X,
    y,
    weeks,
    case_ids,
    week_slices,
    args,
    delay,
    label_seed,
    scenario,
    run_dir,
):
    thresholds, validation_table = calibrate_thresholds(
        X,
        y,
        weeks,
        week_slices,
        args,
        delay,
    )

    validation_table.to_csv(
        run_dir / "validation_windows.csv",
        index=False,
        encoding="utf-8-sig",
    )

    (run_dir / "thresholds.json").write_text(
        json.dumps(
            thresholds,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 测试首周开始前，用最新可用标签统一初始化。
    initial_cutoff = args.test_start - delay - 1

    initial_model, initial_seconds = fit_model(
        X,
        y,
        weeks,
        initial_cutoff,
        args.train_window,
        args.trees,
    )

    models = {
        strategy: initial_model
        for strategy in STRATEGIES
    }

    versions = {
        strategy: 0
        for strategy in STRATEGIES
    }

    fitting_seconds = {
        strategy: 0.0
        for strategy in STRATEGIES
    }

    last_update = {
        strategy: args.test_start - 1
        for strategy in STRATEGIES
    }

    predictions = {
        strategy: np.full(
            len(y),
            np.nan,
            dtype=np.float64,
        )
        for strategy in STRATEGIES
    }

    weekly_rows = []
    update_rows = []
    final_week = int(weeks.max())

    print(
        f"\n场景={scenario}，标签种子={label_seed}，"
        f"延迟={delay}周\n"
        f"初始训练周={initial_cutoff-args.train_window+1}"
        f"—{initial_cutoff}\n"
        f"Brier阈值={thresholds['brier']:.6f}，"
        f"AUC阈值={thresholds['auc']:.6f}",
        flush=True,
    )

    for calendar_week in range(
        args.test_start,
        final_week + 1,
    ):
        rows = week_slices[calendar_week]
        versions_used = versions.copy()

        # 1. 先预测本周新申请。
        for strategy in STRATEGIES:
            predictions[strategy][rows] = (
                models[strategy].predict_proba(
                    X.iloc[rows]
                )[:, 1]
            )

        # 2. 周末获得延迟到达的标签。
        latest_mature = calendar_week - delay

        cohort_weeks = list(
            range(
                latest_mature - args.monitor_window + 1,
                latest_mature + 1,
            )
        )

        # 新测试模型部署后重新积累监测历史。
        # 不用新模型回算过去尚未部署时的预测。
        monitor_ready = (
            cohort_weeks[0] >= args.test_start
        )

        monitors = {}
        update_flags = {}

        for strategy in STRATEGIES:
            monitor_brier = np.nan
            monitor_auc = np.nan

            if monitor_ready:
                actual = np.concatenate(
                    [
                        y[week_slices[w]]
                        for w in cohort_weeks
                    ]
                )

                if monitor_eligible(actual, args):
                    predicted = np.concatenate(
                        [
                            predictions[strategy][
                                week_slices[w]
                            ]
                            for w in cohort_weeks
                        ]
                    )

                    if not np.isfinite(predicted).all():
                        raise ValueError(
                            "监测窗口缺少历史在线预测。"
                        )

                    monitor_brier = float(
                        np.mean(
                            (actual - predicted) ** 2
                        )
                    )

                    monitor_auc = float(
                        roc_auc_score(
                            actual,
                            predicted,
                        )
                    )

            alarm = False

            if strategy == "brier_trigger":
                alarm = bool(
                    np.isfinite(monitor_brier)
                    and monitor_brier
                    > thresholds["brier"]
                )

            elif strategy == "auc_trigger":
                alarm = bool(
                    np.isfinite(monitor_auc)
                    and monitor_auc
                    < thresholds["auc"]
                )

            scheduled = False

            if strategy == "periodic_4":
                scheduled = (
                    (
                        calendar_week
                        - args.test_start
                        + 1
                    ) % 4 == 0
                )

            elif strategy == "periodic_8":
                scheduled = (
                    (
                        calendar_week
                        - args.test_start
                        + 1
                    ) % 8 == 0
                )

            triggered = (
                alarm
                and calendar_week
                - last_update[strategy] >= 4
            )

            update_flags[strategy] = bool(
                calendar_week < final_week
                and (scheduled or triggered)
            )

            monitors[strategy] = {
                "brier": monitor_brier,
                "auc": monitor_auc,
                "alarm": alarm,
            }

        # 3. 同周更新策略共享相同训练数据和拟合结果。
        if any(update_flags.values()):
            updated_model, seconds = fit_model(
                X,
                y,
                weeks,
                latest_mature,
                args.train_window,
                args.trees,
            )

            train_mask = (
                (
                    weeks
                    > latest_mature
                    - args.train_window
                )
                & (weeks <= latest_mature)
            )

            for strategy in STRATEGIES:
                if not update_flags[strategy]:
                    continue

                models[strategy] = updated_model
                versions[strategy] += 1
                fitting_seconds[strategy] += seconds
                last_update[strategy] = calendar_week

                post_shock_fraction = np.nan

                if scenario == "semi_conditional":
                    post_shock_fraction = float(
                        (
                            weeks[train_mask]
                            >= args.shock_week
                        ).mean()
                    )

                update_rows.append({
                    "strategy": strategy,
                    "update_week": calendar_week,
                    "deployment_week": calendar_week + 1,
                    "training_start_week": (
                        latest_mature
                        - args.train_window
                        + 1
                    ),
                    "training_end_week": latest_mature,
                    "applications": int(
                        train_mask.sum()
                    ),
                    "defaults": int(
                        y[train_mask].sum()
                    ),
                    "post_shock_fraction": (
                        post_shock_fraction
                    ),
                    "fit_seconds": seconds,
                })

        # 当前周评价使用更新前保存的预测。
        # 真实标签在这里仅用于事后评价，不参与提前更新。
        for strategy in STRATEGIES:
            weekly_rows.append({
                "week": calendar_week,
                "strategy": strategy,
                "model_version_used": (
                    versions_used[strategy]
                ),
                "latest_mature_week": latest_mature,
                "monitor_brier": (
                    monitors[strategy]["brier"]
                ),
                "monitor_auc": (
                    monitors[strategy]["auc"]
                ),
                "brier_threshold": thresholds["brier"],
                "auc_threshold": thresholds["auc"],
                "alarm": (
                    monitors[strategy]["alarm"]
                ),
                "updated_at_week_end": (
                    update_flags[strategy]
                ),
                **evaluate(
                    y[rows],
                    predictions[strategy][rows],
                ),
            })

        print(
            f"  第{calendar_week}周完成，"
            f"更新策略数={sum(update_flags.values())}",
            flush=True,
        )

    weekly = pd.DataFrame(weekly_rows)

    weekly.to_csv(
        run_dir / "weekly_timeline.csv",
        index=False,
        encoding="utf-8-sig",
    )

    update_columns = [
        "strategy",
        "update_week",
        "deployment_week",
        "training_start_week",
        "training_end_week",
        "applications",
        "defaults",
        "post_shock_fraction",
        "fit_seconds",
    ]

    updates = pd.DataFrame(
        update_rows,
        columns=update_columns,
    )

    updates.to_csv(
        run_dir / "update_events.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_mask = weeks >= args.test_start

    periods = {
        "full_test": test_mask,
    }

    if scenario == "semi_conditional":
        periods.update({
            "pre_shock": (
                test_mask
                & (weeks < args.shock_week)
            ),
            "post_shock": (
                test_mask
                & (weeks >= args.shock_week)
            ),
            "after_first_possible_response": (
                test_mask
                & (
                    weeks
                    >= args.shock_week
                    + delay
                    + 1
                )
            ),
        })

    summary_rows = []

    for strategy in STRATEGIES:
        strategy_weekly = weekly.loc[
            weekly["strategy"] == strategy
        ]

        alarm_weeks = strategy_weekly.loc[
            strategy_weekly["alarm"],
            "week",
        ].tolist()

        strategy_updates = [
            row
            for row in update_rows
            if row["strategy"] == strategy
        ]

        affected_alarms = [
            week
            for week in alarm_weeks
            if week >= args.shock_week + delay
        ]

        affected_updates = [
            row
            for row in strategy_updates
            if row["training_end_week"]
            >= args.shock_week
        ]

        first_alarm = np.nan
        first_update = np.nan

        if scenario == "semi_conditional":
            if affected_alarms:
                first_alarm = min(affected_alarms)

            if affected_updates:
                first_update = affected_updates[0][
                    "update_week"
                ]

        for period, mask in periods.items():
            if not mask.any():
                continue

            summary_rows.append({
                "scenario": scenario,
                "seed": label_seed,
                "label_delay": delay,
                "period": period,
                "strategy": strategy,
                **evaluate(
                    y[mask],
                    predictions[strategy][mask],
                ),
                "retrain_count": versions[strategy],
                "retrain_seconds": (
                    fitting_seconds[strategy]
                ),
                "initial_fit_seconds": initial_seconds,
                "alarm_week_count": len(alarm_weeks),
                "eligible_monitor_week_count": int(
                    strategy_weekly[
                        "monitor_auc"
                    ].notna().sum()
                ),
                "first_affected_alarm_week": first_alarm,
                "first_affected_update_week": first_update,
                "note": (
                    "Update counts and fitting times cover "
                    "the full test period. Fitting time "
                    "excludes monitoring. A post-shock "
                    "alarm is not by itself proof of "
                    "correct drift detection."
                ),
            })

    if args.save_predictions:
        saved = pd.DataFrame({
            "case_id": case_ids[test_mask],
            "week": weeks[test_mask],
            "target": y[test_mask],
        })

        for strategy in STRATEGIES:
            saved[strategy] = (
                predictions[strategy][test_mask]
            )

        saved.to_parquet(
            run_dir / "predictions.parquet",
            index=False,
        )

    return summary_rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="修订版动态信用风险更新实验"
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=[
            "observed",
            "semi_null",
            "semi_conditional",
        ],
        default=[
            "observed",
            "semi_null",
            "semi_conditional",
        ],
    )

    parser.add_argument(
        "--delays",
        nargs="+",
        type=int,
        default=[8],
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="半合成标签随机种子数量，从42开始。",
    )

    parser.add_argument(
        "--validation-start",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--test-start",
        type=int,
        default=73,
    )

    parser.add_argument(
        "--shock-week",
        type=int,
        default=75,
    )

    parser.add_argument(
        "--train-window",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--monitor-window",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--min-apps",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--min-defaults",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--trees",
        type=int,
        default=250,
    )

    parser.add_argument(
        "--save-predictions",
        action="store_true",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if any(
        delay not in (0, 4, 8)
        for delay in args.delays
    ):
        raise ValueError(
            "--delays 仅支持0、4、8。"
        )

    if len(set(args.delays)) != len(args.delays):
        raise ValueError("--delays 不能重复。")

    if len(set(args.scenarios)) != len(args.scenarios):
        raise ValueError("--scenarios 不能重复。")

    if args.seeds < 1:
        raise ValueError("--seeds 必须至少为1。")

    if min(
        args.train_window,
        args.monitor_window,
        args.min_apps,
        args.min_defaults,
        args.trees,
    ) < 1:
        raise ValueError("窗口及样本数参数必须为正。")

    print("正在读取原始数据……", flush=True)

    data, X, features = load_data(args.root)

    weeks = data["WEEK_NUM"].to_numpy(dtype=int)
    observed_y = data["target"].to_numpy(
        dtype=np.int8
    )
    case_ids = data["case_id"].to_numpy()

    minimum_week = int(weeks.min())
    maximum_week = int(weeks.max())

    if not (
        minimum_week
        < args.validation_start
        < args.test_start
        <= args.shock_week
        <= maximum_week
    ):
        raise ValueError("验证、测试或冲击周设置错误。")

    if (
        args.validation_start
        - max(args.delays)
        - args.train_window
        < minimum_week
    ):
        raise ValueError("验证前训练历史不足。")

    expected = set(
        range(minimum_week, maximum_week + 1)
    )

    if set(weeks.tolist()) != expected:
        raise ValueError(
            "时间序列存在缺失周，请先检查周分布。"
        )

    week_slices = {
        week: slice(
            np.searchsorted(
                weeks,
                week,
                side="left",
            ),
            np.searchsorted(
                weeks,
                week,
                side="right",
            ),
        )
        for week in range(
            minimum_week,
            maximum_week + 1,
        )
    }

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    output = (
        args.out
        if args.out is not None
        else (
            args.root
            / "outputs/tables/revised"
            / timestamp
        )
    )

    # 防止覆盖已经生成的实验结果。
    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    configuration = {
        key: (
            str(value)
            if isinstance(value, Path)
            else value
        )
        for key, value in vars(args).items()
    }

    configuration.update({
        "applications": len(data),
        "feature_count": len(features),
        "features": features,
        "python": sys.version,
        "platform": platform.platform(),
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "pyarrow": pa.__version__,
        "model_seed": MODEL_SEED,
        "protocol": (
            "Predict first; receive delayed labels at "
            "week end; deploy updated model next week. "
            "Monitoring history resets at test start."
        ),
        "limitations": [
            (
                "The default test period contains "
                "19 weeks and does not establish "
                "long-run post-shock recovery."
            ),
            (
                "Feature availability at application "
                "time still requires a separate audit."
            ),
            (
                "Semi-synthetic repetitions quantify "
                "label-generation variability, not "
                "real-world external validity."
            ),
        ],
    })

    (output / "config.json").write_text(
        json.dumps(
            configuration,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    observed_counts = (
        pd.DataFrame({
            "week": weeks,
            "target": observed_y,
        })
        .groupby("week")["target"]
        .agg(["size", "sum", "mean"])
    )

    observed_counts.to_csv(
        output / "observed_weekly_counts.csv",
        encoding="utf-8-sig",
    )

    print(
        f"申请数={len(data):,}，"
        f"特征数={len(features)}，"
        f"周范围={minimum_week}—{maximum_week}",
        flush=True,
    )

    print(f"结果目录：{output}", flush=True)

    need_synthetic = any(
        scenario != "observed"
        for scenario in args.scenarios
    )

    probability_before = None
    probability_after = None

    if need_synthetic:
        print(
            "正在构造独立的半合成标签机制……",
            flush=True,
        )

        (
            probability_before,
            probability_after,
            specification,
        ) = build_synthetic_generator(
            X,
            observed_y,
            weeks,
            args.validation_start,
        )

        (output / "synthetic_generator.json").write_text(
            json.dumps(
                specification,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    all_summary_rows = []

    for scenario in args.scenarios:
        if scenario == "observed":
            label_seeds = [42]
        else:
            label_seeds = range(
                42,
                42 + args.seeds,
            )

        for label_seed in label_seeds:
            if scenario == "observed":
                y = observed_y

            else:
                # 相同种子下，无冲击和漂移场景共享随机数。
                uniforms = np.random.default_rng(
                    label_seed
                ).random(len(weeks))

                if scenario == "semi_null":
                    probability = probability_before

                else:
                    probability = np.where(
                        weeks >= args.shock_week,
                        probability_after,
                        probability_before,
                    )

                y = (
                    uniforms < probability
                ).astype(np.int8)

            for delay in args.delays:
                run_name = (
                    f"{scenario}"
                    f"_seed{label_seed}"
                    f"_delay{delay}"
                )

                run_dir = output / run_name
                run_dir.mkdir()

                rows = replay(
                    X,
                    y,
                    weeks,
                    case_ids,
                    week_slices,
                    args,
                    delay,
                    label_seed,
                    scenario,
                    run_dir,
                )

                all_summary_rows.extend(rows)

                # 每个组合完成后保存，避免后续失败丢失已完成结果。
                pd.DataFrame(
                    all_summary_rows
                ).to_csv(
                    output / "strategy_summary.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

    summary = pd.DataFrame(all_summary_rows)

    metric_columns = [
        "roc_auc",
        "average_precision",
        "brier",
        "retrain_count",
        "retrain_seconds",
        "alarm_week_count",
    ]

    group_columns = [
        "scenario",
        "label_delay",
        "period",
        "strategy",
    ]

    summary.groupby(
        group_columns
    )[metric_columns].agg(
        ["mean", "std", "count"]
    ).to_csv(
        output / "summary_mean_std.csv",
        encoding="utf-8-sig",
    )

    # 同一场景、种子、延迟和评价时段内进行配对比较。
    paired_rows = []

    paired_keys = [
        "scenario",
        "seed",
        "label_delay",
        "period",
    ]

    for keys, block in summary.groupby(paired_keys):
        fixed = block.loc[
            block["strategy"] == "fixed"
        ].iloc[0]

        for _, row in block.iterrows():
            paired_rows.append({
                **dict(zip(paired_keys, keys)),
                "strategy": row["strategy"],
                "delta_auc_vs_fixed": (
                    row["roc_auc"]
                    - fixed["roc_auc"]
                ),
                "delta_ap_vs_fixed": (
                    row["average_precision"]
                    - fixed["average_precision"]
                ),
                "delta_brier_vs_fixed": (
                    row["brier"]
                    - fixed["brier"]
                ),
            })

    paired = pd.DataFrame(paired_rows)

    paired.to_csv(
        output / "paired_differences.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired.groupby(group_columns)[[
        "delta_auc_vs_fixed",
        "delta_ap_vs_fixed",
        "delta_brier_vs_fixed",
    ]].agg(
        ["mean", "std", "count"]
    ).to_csv(
        output / "paired_difference_mean_std.csv",
        encoding="utf-8-sig",
    )

    display_columns = [
        "scenario",
        "seed",
        "label_delay",
        "strategy",
        "roc_auc",
        "average_precision",
        "brier",
        "retrain_count",
        "retrain_seconds",
        "alarm_week_count",
    ]

    print("\n全部实验完成。", flush=True)

    print(
        summary.loc[
            summary["period"] == "full_test",
            display_columns,
        ].round(6).to_string(index=False)
    )

    print(f"\n结果目录：{output}")
    print("主结果：strategy_summary.csv")
    print("均值与标准差：summary_mean_std.csv")
    print("配对差异：paired_differences.csv")


if __name__ == "__main__":
    main()
