#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

VARIANTS = ("half_change_first6", "flip_last6")
METRICS = ["roc_auc", "average_precision", "brier"]
STRATEGIES = {
    "fixed", "periodic_4", "periodic_8",
    "brier_trigger", "auc_trigger", "adwin_trigger",
}
PAIRS = [
    ("auc_trigger", "fixed"),
    ("auc_trigger", "periodic_4"),
    ("auc_trigger", "periodic_8"),
    ("auc_trigger", "adwin_trigger"),
]


def load_module(path, name):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_generator(original, variant, reference_spec):
    def generate(X, observed_y, weeks, validation_start):
        before, baseline_after, spec = original(
            X, observed_y, weeks, validation_start
        )

        keys = [
            "features", "medians", "scales",
            "beta_before", "beta_after",
            "intercept_before", "intercept_after",
            "reference_prevalence", "reference_end_exclusive",
        ]
        for key in keys:
            if key == "features":
                matched = spec[key] == reference_spec[key]
            else:
                matched = np.allclose(
                    spec[key], reference_spec[key],
                    rtol=0, atol=1e-12,
                )
            if not matched:
                raise ValueError(f"原机制与参考实验不一致：{key}")

        names = spec["features"]
        if len(names) != 12:
            raise ValueError("本方案要求原机制使用12个特征。")

        beta0 = np.asarray(spec["beta_before"], dtype=float)
        beta1 = beta0.copy()

        if variant == "half_change_first6":
            beta1[:6] = 0.0
        elif variant == "flip_last6":
            beta1[6:] *= -1
        else:
            raise ValueError(variant)

        z = X[names].to_numpy(dtype=float, copy=True)
        medians = np.asarray(spec["medians"])
        scales = np.asarray(spec["scales"])
        z = np.where(np.isfinite(z), z, medians)
        z = np.clip((z - medians) / scales, -4, 4)

        reference = weeks < spec["reference_end_exclusive"]
        score = z @ beta1
        rate = spec["reference_prevalence"]

        intercept = float(brentq(
            lambda a: expit(a + score[reference]).mean() - rate,
            -60, 60,
        ))
        after = expit(intercept + score)

        spec.update({
            "variant": variant,
            "beta_after": beta1.tolist(),
            "intercept_after": intercept,
            "changed_coefficient_count": int(
                np.count_nonzero(beta1 != beta0)
            ),
            "coefficient_change_l2": float(
                np.linalg.norm(beta1 - beta0)
            ),
            "baseline_coefficient_change_l2": float(
                np.linalg.norm(
                    np.asarray(reference_spec["beta_after"]) - beta0
                )
            ),
            "reference_mean_probability_before": float(
                before[reference].mean()
            ),
            "reference_mean_probability_after": float(
                after[reference].mean()
            ),
            "reference_mean_abs_probability_change": float(
                np.abs(after[reference] - before[reference]).mean()
            ),
            "baseline_reference_mean_abs_probability_change": float(
                np.abs(
                    baseline_after[reference] - before[reference]
                ).mean()
            ),
            "note": (
                "Additional mechanism sensitivity experiment. "
                "Unchanged pre-shock generator and paired uniform seeds. "
                "Actual weekly prevalence is not fixed."
            ),
        })
        return before, after, spec

    return generate


def full_summary(path):
    df = pd.read_csv(path)
    df = df.loc[
        df["scenario"].eq("semi_conditional")
        & df["period"].eq("full_test")
        & df["label_delay"].eq(8)
    ].copy()

    if df.duplicated(["seed", "strategy"]).any():
        raise ValueError(f"存在重复结果：{path}")

    for seed in range(42, 62):
        actual = set(df.loc[df.seed.eq(seed), "strategy"])
        if actual != STRATEGIES:
            raise ValueError(f"{path}：seed={seed}缺少六种策略。")

    if len(df) != 120:
        raise ValueError(f"{path}：预期120行，实际{len(df)}。")

    return df


def install_frozen_calibration(base, extension, reference, run_dir):
    original_calibrate = base.calibrate_thresholds
    extension.install_adwin(base, run_dir)
    extended_replay = base.replay
    active = {}

    def calibrated(X, y, weeks, slices, args, delay):
        thresholds, windows = original_calibrate(
            X, y, weeks, slices, args, delay
        )
        old = active["thresholds"]

        for key in ["brier", "auc"]:
            if not np.isclose(
                thresholds[key], old[key], rtol=0, atol=1e-12
            ):
                raise ValueError(
                    f"验证阈值改变：{key}，请检查数据或前置机制。"
                )

        for key, value in old.items():
            if key.startswith("adwin_") or key == "river_version":
                thresholds[key] = value

        thresholds["adwin_reference_selection_seconds"] = old.get(
            "adwin_parameter_selection_seconds", 0
        )
        thresholds["adwin_parameter_selection_seconds"] = 0.0
        thresholds["adwin_parameter_source"] = str(active["source"])
        thresholds["adwin_parameters_frozen_from_reference"] = True

        print(
            f'ADWIN沿用参考参数：delta={thresholds["adwin_delta"]}',
            flush=True,
        )
        return thresholds, windows

    def replay(
        X, y, weeks, case_ids, slices, args,
        delay, seed, scenario, directory,
    ):
        path = (
            reference
            / f"semi_conditional_seed{seed}_delay8"
            / "thresholds.json"
        )
        old = json.loads(path.read_text(encoding="utf-8"))

        if old["river_version"] != extension.river.__version__:
            raise ValueError("River版本与参考运行不一致，请使用原环境。")

        if old["adwin_settings"] != extension.ADWIN_SETTINGS:
            raise ValueError("ADWIN固定设置与参考运行不一致。")

        active.update(thresholds=old, source=path)
        return extended_replay(
            X, y, weeks, case_ids, slices, args,
            delay, seed, scenario, directory,
        )

    base.calibrate_thresholds = calibrated
    base.replay = replay


def verify_pre_shock(reference, run_dir):
    for seed in range(42, 62):
        name = f"semi_conditional_seed{seed}_delay8"
        cols = ["case_id", "week", "target", "fixed"]

        a = pd.read_parquet(
            reference / name / "predictions.parquet", columns=cols
        )
        b = pd.read_parquet(
            run_dir / name / "predictions.parquet", columns=cols
        )

        if not np.array_equal(
            a[["case_id", "week"]], b[["case_id", "week"]]
        ):
            raise ValueError(f"seed={seed}测试申请不一致。")

        pre = a.week.lt(75)
        if not np.array_equal(
            a.loc[pre, "target"], b.loc[pre, "target"]
        ):
            raise ValueError(f"seed={seed}冲击前标签不一致。")

        if not np.allclose(
            a.loc[pre, "fixed"], b.loc[pre, "fixed"],
            rtol=0, atol=1e-12,
        ):
            raise ValueError(f"seed={seed}初始预测不一致。")


def summarize(blocks, output):
    df = pd.concat(blocks, ignore_index=True)
    df.to_csv(
        output / "robustness_strategy_summary.csv",
        index=False, encoding="utf-8-sig",
    )

    metrics = METRICS + ["retrain_count", "alarm_week_count"]
    summary = df.groupby(
        ["mechanism", "strategy"]
    )[metrics].agg(["mean", "std", "count"])
    summary.columns = ["__".join(x) for x in summary.columns]
    summary.reset_index().to_csv(
        output / "robustness_mean_std.csv",
        index=False, encoding="utf-8-sig",
    )

    rng = np.random.default_rng(20261127)
    rows = []

    for mechanism, block in df.groupby("mechanism"):
        for first, second in PAIRS:
            a = block[block.strategy.eq(first)].set_index(
                "seed"
            ).sort_index()
            b = block[block.strategy.eq(second)].set_index(
                "seed"
            ).sort_index()

            if not a.index.equals(b.index):
                raise ValueError("配对种子不一致。")

            diff = (
                a[METRICS].to_numpy() - b[METRICS].to_numpy()
            )
            draws = rng.integers(
                0, len(a), size=(10000, len(a))
            )
            boot = diff[draws].mean(axis=1)
            matched = bool(
                (a.retrain_count.eq(2) & b.retrain_count.eq(2)).all()
            )

            for j, metric in enumerate(METRICS):
                lower, upper = np.quantile(
                    boot[:, j], [0.025, 0.975]
                )
                rows.append({
                    "mechanism": mechanism,
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "mean_delta": float(diff[:, j].mean()),
                    "ci95_lower": float(lower),
                    "ci95_upper": float(upper),
                    "first_mean_updates": float(
                        a.retrain_count.mean()
                    ),
                    "second_mean_updates": float(
                        b.retrain_count.mean()
                    ),
                    "both_two_updates_in_all_seeds": matched,
                    "n_seeds": len(a),
                })

    intervals = pd.DataFrame(rows)
    intervals.to_csv(
        output / "robustness_paired_ci.csv",
        index=False, encoding="utf-8-sig",
    )
    intervals[
        intervals["both_two_updates_in_all_seeds"]
    ].to_csv(
        output / "equal_realized_two_update_pairs.csv",
        index=False, encoding="utf-8-sig",
    )

    print("\n已完成机制的均值：", flush=True)
    print(df.groupby(["mechanism", "strategy"])[
        METRICS + ["retrain_count"]
    ].mean().to_string())

    print("\nAUC触发策略的配对区间：", flush=True)
    print(intervals[[
        "mechanism", "second", "metric",
        "mean_delta", "ci95_lower", "ci95_upper",
    ]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    reference = args.reference.resolve()
    old_spec = json.loads(
        (reference / "synthetic_generator.json").read_text(
            encoding="utf-8"
        )
    )

    baseline = full_summary(reference / "strategy_summary.csv")
    baseline["mechanism"] = "baseline_flip_first6"
    blocks = [baseline]

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = root / "outputs/tables/drift_robustness" / stamp
    output.mkdir(parents=True, exist_ok=False)

    original_path = root / "scripts/11_revised_experiments.py"
    extension_path = root / "scripts/17_run_adwin_comparison.py"

    protocol = {
        "reference_run": str(reference),
        "new_variants": VARIANTS,
        "label_seeds": list(range(42, 62)),
        "label_delay": 8,
        "training_window": 16,
        "monitor_window": 4,
        "adwin_parameters": (
            "Frozen from each reference seed validation file"
        ),
        "original_script_sha256": hashlib.sha256(
            original_path.read_bytes()
        ).hexdigest(),
        "adwin_script_sha256": hashlib.sha256(
            extension_path.read_bytes()
        ).hexdigest(),
        "note": (
            "Exploratory mechanism sensitivity. "
            "Intervals quantify label-seed variation, not "
            "external-bank uncertainty. Report both new settings. "
            "Equal realized update counts are not a prospective "
            "fixed-budget experiment."
        ),
    }
    (output / "robustness_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for variant in VARIANTS:
        print(f"\n新增机制：{variant}", flush=True)
        run_dir = output / variant
        base = load_module(original_path, f"base_{variant}")
        extension = load_module(
            extension_path, f"adwin_{variant}"
        )

        base.build_synthetic_generator = make_generator(
            base.build_synthetic_generator, variant, old_spec
        )
        install_frozen_calibration(
            base, extension, reference, run_dir
        )

        sys.argv = [
            str(original_path),
            "--root", str(root),
            "--out", str(run_dir),
            "--scenarios", "semi_conditional",
            "--delays", "8",
            "--seeds", "20",
            "--train-window", "16",
            "--monitor-window", "4",
            "--validation-start", "50",
            "--test-start", "73",
            "--shock-week", "75",
            "--trees", "250",
            "--min-apps", "1000",
            "--min-defaults", "20",
            "--save-predictions",
        ]

        base.main()
        verify_pre_shock(reference, run_dir)

        block = full_summary(
            run_dir / "strategy_summary.csv"
        )
        block["mechanism"] = variant
        blocks.append(block)
        summarize(blocks, output)

        print(
            f"\n{variant}完成，冲击前一致性核验通过。",
            flush=True,
        )

    print(f"\n漂移机制敏感性实验完成：{output}", flush=True)


if __name__ == "__main__":
    main()
