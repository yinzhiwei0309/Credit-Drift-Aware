#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import river
from river.drift import ADWIN


# 预先固定候选值，不根据测试结果修改。
DELTAS = (0.0002, 0.002, 0.02)

# 选择验证期合格监测周中，报警周数不超过1的最大delta。
# 这是报警预算，不是“已知误报率”。
VALIDATION_ALARM_BUDGET = 1

ADWIN_SETTINGS = {
    "clock": 32,
    "max_buckets": 5,
    "min_window_length": 5,
    "grace_period": 10,
}


def new_detector(delta):
    return ADWIN(
        delta=float(delta),
        **ADWIN_SETTINGS,
    )


def replace_once(source, old, new):
    count = source.count(old)

    if count != 1:
        raise RuntimeError(
            f"原回放脚本结构不匹配：匹配数={count}\n"
            f"位置：{old[:90]!r}\n"
            "已停止，原文件未修改。"
        )

    return source.replace(old, new, 1)


def install_adwin(base, output):
    if "adwin_trigger" in base.STRATEGIES:
        raise RuntimeError("原脚本已有ADWIN，不能重复添加。")

    original_calibrate = base.calibrate_thresholds

    def calibrated(X, y, weeks, slices, args, delay):
        thresholds, table = original_calibrate(
            X, y, weeks, slices, args, delay
        )

        validation_model, _ = base.fit_model(
            X,
            y,
            weeks,
            args.validation_start - delay - 1,
            args.train_window,
            args.trees,
        )

        # 只使用测试开始前已经成熟的验证标签。
        # 验证预测模型保持固定。
        losses = {}

        for cohort in range(
            args.validation_start,
            args.test_start,
        ):
            if cohort + delay >= args.test_start:
                continue

            rows = slices[cohort]
            probabilities = validation_model.predict_proba(
                X.iloc[rows]
            )[:, 1]

            losses[cohort] = (
                y[rows] - probabilities
            ) ** 2

        eligible_weeks = set(
            table["calendar_week"].astype(int)
        )

        candidate_results = []
        start = perf_counter()

        for delta in DELTAS:
            detector = new_detector(delta)
            alarm_weeks = []
            raw_detections = 0

            for week in range(
                args.validation_start,
                args.test_start,
            ):
                cohort = week - delay
                detections = 0

                if cohort in losses:
                    for value in losses[cohort]:
                        detector.update(float(value))
                        detections += int(
                            detector.drift_detected
                        )

                raw_detections += detections

                if detections and week in eligible_weeks:
                    alarm_weeks.append(week)

            candidate_results.append({
                "delta": delta,
                "eligible_alarm_weeks": len(alarm_weeks),
                "alarm_weeks": alarm_weeks,
                "raw_detections": raw_detections,
            })

        acceptable = [
            row
            for row in candidate_results
            if row["eligible_alarm_weeks"]
            <= VALIDATION_ALARM_BUDGET
        ]

        if acceptable:
            selected_delta = max(
                row["delta"] for row in acceptable
            )
        else:
            selected_delta = min(DELTAS)

        thresholds.update({
            "adwin_delta": float(selected_delta),
            "adwin_validation_alarm_budget":
                VALIDATION_ALARM_BUDGET,
            "adwin_validation_budget_met": bool(acceptable),
            "adwin_validation_candidates":
                candidate_results,
            "adwin_settings": ADWIN_SETTINGS,
            "adwin_input":
                "per-application squared prediction error",
            "adwin_direction":
                "two-sided mean change",
            "adwin_reset": (
                "new at test start; "
                "native River reset after detection; "
                "new after own retraining"
            ),
            "adwin_warmup": (
                "four matured test cohorts and "
                "same minimum sample counts as other monitors"
            ),
            "river_version": river.__version__,
            "adwin_parameter_selection_seconds":
                perf_counter() - start,
        })

        print(
            "\nADWIN验证选择："
            f"delta={selected_delta}，"
            f"满足报警预算={bool(acceptable)}",
            flush=True,
        )

        if not acceptable:
            print(
                "注意：候选参数均未满足验证报警预算，"
                "按预设规则使用最小delta；"
                "该情况已记录，不使用测试结果重新调参。",
                flush=True,
            )

        return thresholds, table

    # 读取原回放函数，只在内存中扩展，不修改原文件。
    source = inspect.getsource(base.replay)

    source = replace_once(
        source,
        "    weekly_rows = []\n",
        '    detector = new_detector(thresholds["adwin_delta"])\n'
        "    adwin_event_rows = []\n"
        "    weekly_rows = []\n",
    )

    source = replace_once(
        source,
        "        monitors = {}\n",
        '''        # 每个成熟队列只输入一次。
        # 使用该队列当时实际发出的预测，禁止回算。
        adwin_events = 0
        adwin_start = perf_counter()

        if latest_mature >= args.test_start:
            mature_rows = week_slices[latest_mature]
            p = predictions["adwin_trigger"][mature_rows]

            if not np.isfinite(p).all():
                raise ValueError("ADWIN成熟队列缺少原始预测。")

            losses = (y[mature_rows] - p) ** 2

            for position, value in enumerate(losses):
                detector.update(float(value))

                if detector.drift_detected:
                    adwin_events += 1
                    adwin_event_rows.append({
                        "calendar_week": calendar_week,
                        "application_week": latest_mature,
                        "cohort_position": position,
                        "case_id": int(
                            case_ids[mature_rows][position]
                        ),
                        "delta": thresholds["adwin_delta"],
                    })

        adwin_seconds = perf_counter() - adwin_start
        adwin_width = float(detector.width)
        monitors = {}
''',
    )

    source = replace_once(
        source,
        "            scheduled = False\n",
        '''            if strategy == "adwin_trigger":
                # 与原监测规则使用相同的启动和样本资格。
                # 原函数负责4周最小更新间隔及末周不更新。
                alarm = bool(
                    adwin_events
                    and np.isfinite(monitor_brier)
                )

            scheduled = False
''',
    )

    source = replace_once(
        source,
        "                last_update[strategy] = calendar_week\n",
        "                last_update[strategy] = calendar_week\n"
        '                if strategy == "adwin_trigger":\n'
        "                    detector = new_detector(\n"
        '                        thresholds["adwin_delta"]\n'
        "                    )\n",
    )

    source = replace_once(
        source,
        '                "week": calendar_week,\n',
        '''                "week": calendar_week,
                "adwin_delta": (
                    thresholds["adwin_delta"]
                    if strategy == "adwin_trigger"
                    else np.nan
                ),
                "adwin_raw_detections": (
                    adwin_events
                    if strategy == "adwin_trigger"
                    else 0
                ),
                "adwin_width_before_model_reset": (
                    adwin_width
                    if strategy == "adwin_trigger"
                    else np.nan
                ),
                "adwin_monitor_seconds": (
                    adwin_seconds
                    if strategy == "adwin_trigger"
                    else 0.0
                ),
                "adwin_reset_after_update": bool(
                    strategy == "adwin_trigger"
                    and update_flags[strategy]
                ),
''',
    )

    source = replace_once(
        source,
        "    return summary_rows\n",
        '''    pd.DataFrame(
        adwin_event_rows,
        columns=[
            "calendar_week",
            "application_week",
            "cohort_position",
            "case_id",
            "delta",
        ],
    ).to_csv(
        run_dir / "adwin_raw_events.csv",
        index=False,
        encoding="utf-8-sig",
    )

    monitoring_seconds = float(
        weekly["adwin_monitor_seconds"].sum()
    )

    for row in summary_rows:
        row["adwin_monitor_seconds"] = (
            monitoring_seconds
            if row["strategy"] == "adwin_trigger"
            else 0.0
        )

    return summary_rows
''',
    )

    compile(source, "<ADWIN extended replay>", "exec")

    output.parent.mkdir(parents=True, exist_ok=True)

    source_path = output.parent / (
        output.name + "_replay_source.py"
    )
    source_path.write_text(source, encoding="utf-8")

    base.STRATEGIES = (
        *base.STRATEGIES,
        "adwin_trigger",
    )

    base.calibrate_thresholds = calibrated

    base.__dict__.update({
        "new_detector": new_detector,
        "perf_counter": perf_counter,
    })

    exec(
        compile(source, str(source_path), "exec"),
        base.__dict__,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--out", type=Path)

    args = parser.parse_args()

    if args.seeds < 1:
        parser.error("--seeds必须至少为1。")

    root = args.root.resolve()
    original = root / "scripts/11_revised_experiments.py"

    if not original.is_file():
        raise FileNotFoundError(original)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output = (
        args.out.resolve()
        if args.out
        else root / "outputs/tables/adwin_comparison" / timestamp
    )

    if output.exists():
        raise FileExistsError(
            f"拒绝覆盖已有结果：{output}"
        )

    spec = importlib.util.spec_from_file_location(
        "revised_with_adwin",
        original,
    )
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    install_adwin(base, output)

    sys.argv = [
        str(original),
        "--root", str(root),
        "--out", str(output),
        "--scenarios",
        "observed",
        "semi_conditional",
        "semi_null",
        "--delays", "8",
        "--seeds", str(args.seeds),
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

    print(
        "\n原134特征；六种策略；"
        f"真实标签1次，两个半合成场景各{args.seeds}个种子。",
        flush=True,
    )

    base.main()

    metadata = {
        "base_script_sha256": hashlib.sha256(
            original.read_bytes()
        ).hexdigest(),
        "river_version": river.__version__,
        "delta_candidates": DELTAS,
        "validation_alarm_budget":
            VALIDATION_ALARM_BUDGET,
        "settings": ADWIN_SETTINGS,
        "minimum_update_interval_weeks": 4,
        "label_delay": 8,
        "training_window": 16,
        "common_monitoring_window": 4,
        "note": (
            "ADWIN uses an adaptive application-level window. "
            "The four-week window determines common eligibility "
            "and the original monitoring scores. "
            "No test outcomes select delta."
        ),
    }

    (output / "adwin_protocol.json").write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nADWIN对照完成：{output}", flush=True)


if __name__ == "__main__":
    main()
