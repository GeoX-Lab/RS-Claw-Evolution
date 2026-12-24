#!/usr/bin/env python3
"""计算排除训练集题目后的 eval 正确率。

用法:
    python eval_exclude_train_questions.py --results <results_summary.json> [--train benchmark/train.json]

输出:
    原始正确率 + 排除训练集题目后的正确率（同时统计 correct / raw_correct / effective_correct）。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def load_train_question_ids(train_path: str) -> set[str]:
    with open(train_path, encoding="utf-8") as f:
        train_data = json.load(f)
    if isinstance(train_data, dict):
        return set(train_data.keys())
    return {str(q["question_id"]) for q in train_data}


def compute_stats(results: list[dict], exclude_ids: set[str] | None = None) -> dict:
    if exclude_ids is None:
        subset = results
    else:
        subset = [r for r in results if str(r["question_id"]) not in exclude_ids]

    total = len(subset)
    if total == 0:
        return {"total": 0, "correct": 0, "raw_correct": 0, "effective_correct": 0,
                "accuracy": 0, "raw_accuracy": 0, "effective_accuracy": 0}

    correct = sum(1 for r in subset if r.get("correct"))
    raw_correct = sum(1 for r in subset if r.get("raw_correct", r.get("correct", False)))
    effective_correct = sum(1 for r in subset if r.get("effective_correct", r.get("correct", False)))
    return {
        "total": total,
        "correct": correct,
        "raw_correct": raw_correct,
        "effective_correct": effective_correct,
        "accuracy": round(correct / total, 4),
        "raw_accuracy": round(raw_correct / total, 4),
        "effective_accuracy": round(effective_correct / total, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="计算排除训练集题目后的 eval 正确率")
    parser.add_argument("--results", required=True, help="Path to results_summary.json")
    parser.add_argument("--train", default="benchmark/train.json", help="Path to train.json")
    args = parser.parse_args()

    results_path = Path(args.results)
    train_path = Path(args.train)

    if not results_path.is_file():
        raise FileNotFoundError(f"Results not found: {results_path}")
    if not train_path.is_file():
        raise FileNotFoundError(f"Train set not found: {train_path}")

    summary = json.loads(results_path.read_text(encoding="utf-8"))
    results = summary.get("results", [])
    train_ids = load_train_question_ids(str(train_path))

    all_stats = compute_stats(results)
    filtered_stats = compute_stats(results, train_ids)

    # 找出被排除的具体题目
    excluded_results = [r for r in results if str(r["question_id"]) in train_ids]
    excluded_correct = sum(1 for r in excluded_results if r.get("correct"))

    print("=" * 60)
    print(f"结果文件: {results_path}")
    print(f"训练集:   {train_path} ({len(train_ids)} 题)")
    print("=" * 60)

    print(f"\n{'指标':<25} {'原始(全部)':>12} {'排除训练集':>12}")
    print("-" * 55)
    print(f"{'总题数':<25} {all_stats['total']:>12} {filtered_stats['total']:>12}")
    print(f"{'correct':<25} {all_stats['correct']:>12} {filtered_stats['correct']:>12}")
    print(f"{'raw_correct':<25} {all_stats['raw_correct']:>12} {filtered_stats['raw_correct']:>12}")
    print(f"{'effective_correct':<25} {all_stats['effective_correct']:>12} {filtered_stats['effective_correct']:>12}")
    print(f"{'accuracy':<25} {all_stats['accuracy']:>12.4f} {filtered_stats['accuracy']:>12.4f}")
    print(f"{'raw_accuracy':<25} {all_stats['raw_accuracy']:>12.4f} {filtered_stats['raw_accuracy']:>12.4f}")
    print(f"{'effective_accuracy':<25} {all_stats['effective_accuracy']:>12.4f} {filtered_stats['effective_accuracy']:>12.4f}")

    print(f"\n排除的训练集题目 ({len(excluded_results)} 题):")
    for r in excluded_results:
        qid = r["question_id"]
        c = "Y" if r.get("correct") else "N"
        raw_c = "Y" if r.get("raw_correct", r.get("correct", False)) else "N"
        eff_c = "Y" if r.get("effective_correct", r.get("correct", False)) else "N"
        print(f"  q{qid}: correct={c}  raw={raw_c}  effective={eff_c}")
    print(f"  训练集题目中正确: {excluded_correct}/{len(excluded_results)}")

    # 检查是否有不在训练集中的题目被遗漏
    all_ids = {str(r["question_id"]) for r in results}
    missing = train_ids - all_ids
    if missing:
        print(f"\n注意: 训练集中有 {len(missing)} 题不在 eval 结果中: {sorted(missing)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
