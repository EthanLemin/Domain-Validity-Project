"""
evaluate.py

End-to-end evaluation of the Domain Risk API against labelled datasets.

Usage:
    # Proportional to dataset sizes (default):
    python tests/evaluate.py \
        --benign    dataset/CSV_benign.csv \
        --malicious dataset/CSV_malicious.csv \
        --phishing  dataset/CSV_phishing.csv \
        --spam      dataset/CSV_spam.csv \
        --sample    1000 \
        --output    tests/results.csv

    # Real-world ratio (80% benign / 20% malicious):
    python tests/evaluate.py \
        --benign    dataset/CSV_benign.csv \
        --malicious dataset/CSV_malicious.csv \
        --phishing  dataset/CSV_phishing.csv \
        --spam      dataset/CSV_spam.csv \
        --sample    1000 \
        --realworld \
        --output    tests/results.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
import asyncio
import random
import time

import httpx

from clean_data import load_domains_from_csv
from report import EvalResult, generate_report


# Real-world internet traffic is roughly 80% benign / 20% malicious.
REALWORLD_BENIGN_RATIO = 0.80


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------

async def analyze_domain(
    client: httpx.AsyncClient,
    domain: str,
    true_label: str,
    api_url: str,
    semaphore: asyncio.Semaphore,
) -> EvalResult:
    """Call the /analyze endpoint and return a labeled result."""
    async with semaphore:
        try:
            response = await client.post(
                api_url,
                json={"domain": domain},
                timeout=90.0,
            )
            response.raise_for_status()
            data = response.json()

            score = data.get("score", 0)
            predicted = "malicious" if score >= args.threshold else "benign"

            return EvalResult(
                domain=domain,
                true_label=true_label,
                predicted_label=predicted,
                raw_score=data.get("score", 0.0),
            )

        except httpx.HTTPStatusError as e:
            return EvalResult(
                domain=domain,
                true_label=true_label,
                predicted_label="unknown",
                raw_score=0.0,
                error=f"HTTP {e.response.status_code}",
            )
        except httpx.TimeoutException:
            return EvalResult(
                domain=domain,
                true_label=true_label,
                predicted_label="unknown",
                raw_score=0.0,
                error="Timeout",
            )
        except Exception as e:
            return EvalResult(
                domain=domain,
                true_label=true_label,
                predicted_label="unknown",
                raw_score=0.0,
                error=str(e),
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_sample_summary(sampled: list[tuple[str, str]]) -> None:
    total = len(sampled)
    benign_count    = sum(1 for _, l in sampled if l == "benign")
    malicious_count = sum(1 for _, l in sampled if l == "malicious")
    print(
        f"\n  Final sample : {total} domains — "
        f"{benign_count} benign ({benign_count / total:.1%}) / "
        f"{malicious_count} malicious ({malicious_count / total:.1%})"
    )


# ---------------------------------------------------------------------------
# Sampling strategies
# ---------------------------------------------------------------------------

def _sample_realworld(
    loaded: dict[str, list[str]],
    labels: dict[str, str],
    sample_size: int,
) -> list[tuple[str, str]]:
    """
    Sample with an 80/20 benign/malicious split reflecting real-world traffic.
    Within the malicious class, each source is sampled proportionally.
    """
    n_benign    = round(sample_size * REALWORLD_BENIGN_RATIO)
    n_malicious = sample_size - n_benign

    benign_pool = loaded.get("benign", [])
    malicious_sources = {
        name: domains
        for name, domains in loaded.items()
        if labels.get(name) == "malicious"
    }
    malicious_pool_size = sum(len(d) for d in malicious_sources.values())

    # Cap to what's actually available
    n_benign    = min(n_benign,    len(benign_pool))
    n_malicious = min(n_malicious, malicious_pool_size)
    total = n_benign + n_malicious

    print(
        f"\n  Sampling {total} domains with real-world ratio "
        f"({REALWORLD_BENIGN_RATIO:.0%} benign / "
        f"{1 - REALWORLD_BENIGN_RATIO:.0%} malicious):\n"
    )

    sampled: list[tuple[str, str]] = []

    # Benign
    chosen_benign = random.sample(benign_pool, n_benign)
    sampled.extend((d, "benign") for d in chosen_benign)
    print(f"  {'benign':<12} {n_benign:>5} sampled  "
          f"(from {len(benign_pool):>8,}  |  {n_benign / total:.1%} of sample)")

    # Malicious — proportional among sources
    mal_names = list(malicious_sources.keys())
    running = 0
    for i, name in enumerate(mal_names):
        if i == len(mal_names) - 1:
            n = n_malicious - running
        else:
            n = round(n_malicious * len(malicious_sources[name]) / malicious_pool_size)
            n = min(n, len(malicious_sources[name]))
            running += n

        n = max(0, min(n, len(malicious_sources[name])))
        chosen = random.sample(malicious_sources[name], n)
        sampled.extend((d, "malicious") for d in chosen)
        print(f"  {name:<12} {n:>5} sampled  "
              f"(from {len(malicious_sources[name]):>8,}  |  {n / total:.1%} of sample)")

    random.shuffle(sampled)
    _print_sample_summary(sampled)
    return sampled


def _sample_proportional(
    loaded: dict[str, list[str]],
    labels: dict[str, str],
    sample_size: int,
) -> list[tuple[str, str]]:
    """
    Sample proportionally to each dataset's share of the total pool.
    Preserves whatever benign/malicious ratio exists in the datasets.
    """
    total_available = sum(len(d) for d in loaded.values())
    print(f"\n  Sampling {sample_size} domains proportional to dataset sizes:\n")

    names = list(loaded.keys())
    allocations: dict[str, int] = {}
    running_total = 0

    for i, name in enumerate(names):
        if i == len(names) - 1:
            allocations[name] = sample_size - running_total
        else:
            n = round(sample_size * len(loaded[name]) / total_available)
            n = min(n, len(loaded[name]))
            allocations[name] = n
            running_total += n

    sampled: list[tuple[str, str]] = []
    for name, n in allocations.items():
        n = max(0, min(n, len(loaded[name])))
        chosen = random.sample(loaded[name], n)
        sampled.extend((d, labels[name]) for d in chosen)
        print(
            f"  {name:<12} {n:>5} sampled  "
            f"(from {len(loaded[name]):>8,}  |  {n / sample_size:.1%} of sample)"
        )

    random.shuffle(sampled)
    _print_sample_summary(sampled)
    return sampled


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

def load_all_datasets(args: argparse.Namespace) -> list[tuple[str, str]]:
    datasets = {
        "benign":    (args.benign,    "benign"),
        "malicious": (args.malicious, "malicious"),
        "phishing":  (args.phishing,  "malicious"),
        "spam":      (args.spam,      "malicious"),
    }

    loaded: dict[str, list[str]] = {}
    labels: dict[str, str] = {}

    for name, (path_str, label) in datasets.items():
        if not path_str:
            print(f"  [SKIP] No path provided for '{name}' dataset.")
            continue
        path = Path(path_str)
        if not path.exists():
            print(f"  [SKIP] File not found: {path}")
            continue

        print(f"  Loading '{name}' dataset from {path}...")
        domains = load_domains_from_csv(path, domain_column="domain")
        loaded[name] = domains
        labels[name] = label

    if not loaded:
        return []

    total_available = sum(len(d) for d in loaded.values())

    # No sampling — return everything
    if not args.sample:
        all_domains: list[tuple[str, str]] = []
        for name, domains in loaded.items():
            all_domains.extend((d, labels[name]) for d in domains)
        return all_domains

    sample_size = min(args.sample, total_available)
    if sample_size < args.sample:
        print(f"  [WARN] Requested {args.sample} but only {total_available:,} available. Using all.")

    if args.realworld:
        return _sample_realworld(loaded, labels, sample_size)

    return _sample_proportional(loaded, labels, sample_size)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def run_evaluation(args: argparse.Namespace) -> None:
    print("\n" + "=" * 60)
    print("  LOADING DATASETS")
    print("=" * 60)
    all_domains = load_all_datasets(args)

    if not all_domains:
        print("No domains loaded. Check your dataset paths.")
        return

    print(f"\n  API endpoint : {args.url}")
    print(f"  Concurrency  : {args.concurrency}")

    semaphore = asyncio.Semaphore(args.concurrency)
    results: list[EvalResult] = []
    start_time = time.perf_counter()

    async with httpx.AsyncClient() as client:
        tasks = [
            analyze_domain(client, domain, label, args.url, semaphore)
            for domain, label in all_domains
        ]

        total = len(tasks)
        print(f"\n  Running evaluation ({total} domains)...\n")
        completed = 0

        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            completed += 1

            if completed % 10 == 0 or completed == total:
                elapsed = time.perf_counter() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                remaining = (total - completed) / rate if rate > 0 else 0
                print(
                    f"  Progress: {completed}/{total} ({completed / total:.0%})"
                    f" — {rate:.1f} domains/sec"
                    f" — ~{remaining:.0f}s remaining   ",
                    end="\r",
                )

    print()
    elapsed = time.perf_counter() - start_time
    print(f"\n  Evaluation complete in {elapsed:.1f}s")

    generate_report(results)

    if args.output:
        _save_results(results, Path(args.output))
        print(f"  Results saved to {args.output}\n")


def _save_results(results: list[EvalResult], path: Path) -> None:
    import csv
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["domain", "true_label", "predicted_label", "score", "error"])
        for r in results:
            writer.writerow([r.domain, r.true_label, r.predicted_label, r.raw_score, r.error or ""])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Domain Risk API against labelled datasets.")
    parser.add_argument("--benign",      type=str, help="Path to benign CSV dataset")
    parser.add_argument("--malicious",   type=str, help="Path to malicious CSV dataset")
    parser.add_argument("--phishing",    type=str, help="Path to phishing CSV dataset")
    parser.add_argument("--spam",        type=str, help="Path to spam CSV dataset")
    parser.add_argument("--sample",      type=int, default=None,
                        help="Total domains to sample. Omit to run all.")
    parser.add_argument("--realworld",   action="store_true",
                        help=f"Use real-world ratio ({REALWORLD_BENIGN_RATIO:.0%} benign / "
                             f"{1 - REALWORLD_BENIGN_RATIO:.0%} malicious) instead of "
                             f"proportional sampling.")
    parser.add_argument("--url",         type=str, default="http://127.0.0.1:8000/analyze",
                        help="API endpoint URL")
    parser.add_argument("--concurrency", type=int, default=5,
                        help="Max concurrent API requests")
    parser.add_argument("--output",      type=str, default=None,
                        help="Optional path to save raw results as CSV")
    parser.add_argument("--seed",        type=int, default=None,
                        help="Random seed for reproducible sampling")
    parser.add_argument("--threshold", type=int, default=75,
                    help="Score threshold above which a domain is classified as malicious.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
    asyncio.run(run_evaluation(args))