from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from typing import List

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, average_precision_score, precision_recall_curve

import intelligence.lexical as lex
from intelligence.lexical import DomainEncoder, normalize_domain


logger = logging.getLogger("train_lexical")

def setup_logging(verbosity: int) -> None:
    level = logging.INFO if verbosity == 0 else logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

def summarize_threshold(y_true_bin: np.ndarray, scores: np.ndarray, t: float) -> dict:
    pred = (scores >= t).astype(int)

    tp = int(((pred == 1) & (y_true_bin == 1)).sum())
    fp = int(((pred == 1) & (y_true_bin == 0)).sum())
    tn = int(((pred == 0) & (y_true_bin == 0)).sum())
    fn = int(((pred == 0) & (y_true_bin == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    flagged = (tp + fp) / len(y_true_bin)

    return {
        "thr": t,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "flagged_rate": flagged,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn
    }


def extract_domain_from_line(line: str, domain_idx: int) -> str:
    """
    Extract the domain column from a raw CSV line when naive full CSV parsing fails
    due to unquoted commas in later columns (lists, dicts, etc.).

    We assume the domain column is early (e.g. index 4) and itself does not contain commas.
    """
    line = line.rstrip("\n")

    # Split only up to the domain column index, leaving the rest in the last chunk
    parts = line.split(",", domain_idx)
    if len(parts) <= domain_idx:
        return ""

    # parts[domain_idx] contains: "<domain_field>,<rest of line...>"
    tail = parts[domain_idx]
    domain_field = tail.split(",", 1)[0].strip()  # <-- IMPORTANT FIX

    # Handle nan/empty
    if not domain_field or domain_field.lower() == "nan":
        return ""

    # Examples: b'google.com.'  OR  'google.com'  OR  google.com.
    # Strip leading b'' or quotes
    if domain_field.startswith("b'") and domain_field.endswith("'"):
        domain_field = domain_field[2:-1]
    elif domain_field.startswith("b\"") and domain_field.endswith("\""):
        domain_field = domain_field[2:-1]

    # Strip surrounding quotes if present
    if (domain_field.startswith("'") and domain_field.endswith("'")) or (
        domain_field.startswith('"') and domain_field.endswith('"')
    ):
        domain_field = domain_field[1:-1]

    # Strip trailing dot (common in your data: google.com.)
    domain_field = domain_field.strip().strip(".")

    return normalize_domain(domain_field)


# ---------- Data loading ----------
def pick_domain_column_from_header(header_cols: List[str]) -> int:
    """
    Find the domain column index from the header row.
    We only need the index, not full CSV parsing.
    """
    # Try common names, in priority order
    candidates = ["Domain", "Domain_Name", "Domain Name", "domain", "domain_name"]
    for name in candidates:
        if name in header_cols:
            return header_cols.index(name)
    raise ValueError("No domain column found in the dataset header.")


def load_labeled_csv(path: str, label: str) -> pd.DataFrame:
    logger.info(f"Loading {label} dataset: {path}")

    domains: List[str] = []
    raw_rows = 0
    invalid = 0
    sample_pairs: List[tuple[str, str]] = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = next(f, None)
        if header is None:
            raise ValueError(f"{label}: empty file: {path}")

        header_cols = header.rstrip("\n").split(",")
        domain_idx = pick_domain_column_from_header(header_cols)
        logger.info(f"{label}: domain column = '{header_cols[domain_idx]}' (index {domain_idx})")

        for line in f:
            raw_rows += 1

            # pull the raw domain field (pre-normalization) for debugging
            parts = line.rstrip("\n").split(",", domain_idx)
            raw_domain = ""
            if len(parts) > domain_idx:
                raw_domain = parts[domain_idx].split(",", 1)[0].strip()

            norm = extract_domain_from_line(line, domain_idx)
            if norm:
                domains.append(norm)
            else:
                invalid += 1
                if len(sample_pairs) < 8:
                    sample_pairs.append((raw_domain[:120], line[:200].replace("\n", "\\n")))

    logger.info(f"{label}: raw rows read (excluding header) = {raw_rows:,}")
    logger.info(f"{label}: valid domains after normalize = {len(domains):,} | invalid/empty = {invalid:,}")

    if len(domains) == 0:
        logger.error(f"{label}: ZERO valid domains extracted. Here are sample failing lines:")
        for rd, ln in sample_pairs:
            logger.error(f"  raw_domain='{rd}' | line_head='{ln}'")
        raise ValueError(
            f"{label}: extracted 0 valid domains from {path}. "
            f"Likely delimiter/formatting mismatch or domain index wrong."
        )

    out = pd.DataFrame({"domain": domains, "label": label})

    before = len(out)
    out = out.drop_duplicates(subset=["domain"])
    after = len(out)

    logger.info(
        f"{label}: kept rows after per-label dedupe = {after:,} (dropped {before - after:,})"
    )
    return out


# ---------- Main ----------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign", required=True, help="CSV path for benign")
    parser.add_argument("--malware", required=True, help="CSV path for malware")
    parser.add_argument("--spam", required=True, help="CSV path for spam")
    parser.add_argument("--phishing", required=True, help="CSV path for phishing")

    parser.add_argument("--model-name", default="amahdaouy/DomURLs_BERT", help="HF model name for lexical encoding")
    parser.add_argument("--hf-token", default=None, help="HF token if needed")

    parser.add_argument("--out-clf", default="lexical_binary_clf.joblib", help="Output path for trained binary classifier")
    parser.add_argument("--out-meta", default="lexical_binary_meta.json", help="Output path for metadata")

    parser.add_argument("--test-size", type=float, default=0.2, help="Test set size (fraction)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-length", type=int, default=128, help="Max token length for encoding")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for encoding")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="Increase logging verbosity (-v or -vv)")

    args = parser.parse_args()
    setup_logging(args.verbose)

    load_dotenv()
    env_token = os.getenv("HUGGINGFACE_API") or os.getenv("HF_TOKEN")
    hf_token = args.hf_token or env_token

    logger.info(f"Using lexical module at: {lex.__file__}")
    logger.info(f"HF model: {args.model_name}")
    logger.info(f"HF token present: {'yes' if hf_token else 'no'}")

    # Load datasets (robust domain-only loader)
    frames = [
        load_labeled_csv(args.benign, "benign"),
        load_labeled_csv(args.malware, "malicious"),
        load_labeled_csv(args.spam, "malicious"),
        load_labeled_csv(args.phishing, "malicious"),
    ]

    # Combine everything (keep duplicates here to detect conflicts)
    data_all = pd.concat(frames, ignore_index=True)

    # Count how many unique labels each domain has
    label_counts = data_all.groupby("domain")["label"].nunique()
    conflict_domains = label_counts[label_counts > 1]
    if len(conflict_domains) > 0:
        print("\nExample conflicts:")
        example = conflict_domains.index[:5]
        print(data_all[data_all["domain"].isin(example)].sort_values("domain"))

    print("Domains appearing with multiple labels:", len(conflict_domains))

    # If conflicts -> keep the most "malicious" label (benign < malicious)
    label_rank = {"benign": 0, "malicious": 1}
    data = (
        data_all.assign(_rank=data_all["label"].map(label_rank))
                .sort_values("_rank")
                .drop_duplicates(subset=["domain"], keep="last")
                .drop(columns="_rank")
    )

    logger.info(f"Total rows (all labels, after per-label dedupe): {len(data_all):,}")
    logger.info(f"Total unique domains after concat+dedupe: {len(data):,}")
    logger.info("Class distribution (final training data):\n" + str(data["label"].value_counts()))

    X_text = data["domain"].tolist()
    y = data["label"].tolist()

    if len(X_text) == 0:
        raise ValueError("No domains to embed (X_text is empty). Check dataset parsing/extraction logs above.")

    # Encoder
    logger.info("Loading encoder...")
    encoder = DomainEncoder(
        args.model_name,
        token=hf_token,
        max_length=args.max_length,
    )
    logger.info(f"Encoder model type: {type(encoder.model)}")

    # Embed
    logger.info("Embedding domains...")
    embs: List[np.ndarray] = []
    total = len(X_text)
    for i in tqdm(range(0, total, args.batch_size), desc="Embedding", unit="batch"):
        batch = X_text[i : i + args.batch_size]
        embs.append(encoder.embed_batch(batch))

    X = np.vstack(embs)
    logger.info(f"Embeddings shape: {X.shape}")

    # Split
    logger.info("Train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )
    logger.info(f"Train size: {len(y_train):,} | Test size: {len(y_test):,}")

    # Train classifier
    logger.info("Training LogisticRegression (binary)...")
    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
    )
    clf.fit(X_train, y_train)
    logger.info(f"Trained classes: {list(clf.classes_)}")

    # Elavuate
    logger.info("Evaluating...")

    # True binary labels: 1 = malicious, 0 = benign
    y_true = (np.array(y_test) == "malicious").astype(int)

    probs = clf.predict_proba(X_test)
    mal_idx = list(clf.classes_).index("malicious")
    risk_scores = probs[:, mal_idx]  # P(malicious)

    print("\nThreshold sweep (malicious=1):")
    for t in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98]:
        s = summarize_threshold(y_true, risk_scores, t)
        print(
            f"thr={s['thr']:.2f} | prec={s['precision']:.3f} | rec={s['recall']:.3f} | "
            f"FPR={s['fpr']:.3f} | flagged={s['flagged_rate']:.3f} | "
            f"TP={s['tp']} FP={s['fp']} TN={s['tn']} FN={s['fn']}"
        )

    # ROC-AUC (still useful)
    roc_auc = roc_auc_score(y_true, risk_scores)
    print("ROC-AUC:", roc_auc)

    # PR-AUC / Average Precision (more informative under imbalance)
    ap = average_precision_score(y_true, risk_scores)
    print("PR-AUC (Average Precision):", ap)

    # Precision-recall curve (optional, but useful if you want to inspect)
    prec, rec, thresh = precision_recall_curve(y_true, risk_scores)

    # Choose a threshold (start with something conservative; tune later)
    THRESH = 0.90  # <-- try 0.7 / 0.8 / 0.9 / 0.95

    y_pred_bin = (risk_scores >= THRESH).astype(int)
    y_pred_label = np.where(y_pred_bin == 1, "malicious", "benign")

    acc = float(accuracy_score(y_test, y_pred_label))
    logger.info(f"Accuracy@{THRESH:.2f}: {acc:.4f}")

    print(f"\nClassification Report @ threshold={THRESH:.2f}:")
    print(classification_report(y_test, y_pred_label, labels=["benign", "malicious"]))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_label, labels=["benign", "malicious"]))

    print("Malicious rate in test:", y_true.mean())
    print("Predicted malicious rate:", y_pred_bin.mean())

    # Save artifacts
    logger.info(f"Saving classifier to: {args.out_clf}")
    joblib.dump(clf, args.out_clf)

    meta = {
        "model_name": args.model_name,
        "model_version": datetime.now(timezone.utc).isoformat(),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "test_size": args.test_size,
        "seed": args.seed,
        "accuracy": acc,
        "threshold": THRESH,
        "roc_auc": float(roc_auc),
        "pr_auc_avg_precision": float(ap),
        "classes": list(clf.classes_),
        "task": "binary_domain_classification",
        "uses": "DomURLs_BERT CLS embedding + Logistic Regression(binary)",
        "lexical_module_path": lex.__file__,
    }

    logger.info(f"Saving metadata to: {args.out_meta}")
    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info("Done.")


if __name__ == "__main__":
    main()