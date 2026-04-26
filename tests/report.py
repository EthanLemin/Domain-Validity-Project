from __future__ import annotations

from dataclasses import dataclass
from collections import Counter


@dataclass
class EvalResult:
    domain: str
    true_label: str        # "benign" or "malicious"
    predicted_label: str   # "benign" or "malicious"
    raw_score: float
    error: str | None = None


def _safe_div(a: int, b: int) -> float:
    return a / b if b else 0.0


def generate_report(results: list[EvalResult]) -> None:
    """
    Print a full evaluation report to stdout.
    Includes accuracy, per-class precision/recall/F1, and confusion matrix.
    """
    completed = [r for r in results if r.error is None]
    errors    = [r for r in results if r.error is not None]

    total     = len(completed)
    correct   = sum(1 for r in completed if r.true_label == r.predicted_label)

    print("\n" + "=" * 60)
    print("  DOMAIN RISK EVALUATION REPORT")
    print("=" * 60)
    print(f"  Total evaluated : {len(results)}")
    print(f"  Completed       : {total}")
    print(f"  Errors/skipped  : {len(errors)}")
    print(f"  Accuracy        : {_safe_div(correct, total):.2%}  ({correct}/{total})")
    print("=" * 60)

    # --- Per-class metrics ---
    classes = ["benign", "malicious"]
    print("\n  PER-CLASS METRICS\n")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for cls in classes:
        tp = sum(1 for r in completed if r.true_label == cls and r.predicted_label == cls)
        fp = sum(1 for r in completed if r.true_label != cls and r.predicted_label == cls)
        fn = sum(1 for r in completed if r.true_label == cls and r.predicted_label != cls)
        support = sum(1 for r in completed if r.true_label == cls)

        precision = _safe_div(tp, tp + fp)
        recall    = _safe_div(tp, tp + fn)
        f1        = _safe_div(2 * precision * recall, precision + recall)

        print(f"  {cls:<12} {precision:>10.2%} {recall:>10.2%} {f1:>10.2%} {support:>10}")

    # --- Confusion matrix ---
    print("\n" + "=" * 60)
    print("  CONFUSION MATRIX")
    print("  (rows = true label, cols = predicted label)\n")
    print(f"  {'':>12} {'pred:benign':>14} {'pred:malicious':>16}")
    print(f"  {'-'*12} {'-'*14} {'-'*16}")

    for true_cls in classes:
        row_parts = []
        for pred_cls in classes:
            count = sum(
                1 for r in completed
                if r.true_label == true_cls and r.predicted_label == pred_cls
            )
            row_parts.append(f"{count:>14}" if pred_cls == "benign" else f"{count:>16}")
        print(f"  {('true:' + true_cls):<12} {''.join(row_parts)}")

    # --- Error summary ---
    if errors:
        print("\n" + "=" * 60)
        print(f"  ERRORS ({len(errors)} domains failed)\n")
        error_counts = Counter(r.error for r in errors)
        for msg, count in error_counts.most_common():
            print(f"  [{count}x] {msg}")

    print("\n" + "=" * 60 + "\n")