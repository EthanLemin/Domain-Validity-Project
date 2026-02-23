from __future__ import annotations

import argparse
import json

from datetime import datetime
from typing import List, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def pick_domain_column(df: pd.DataFrame) -> str:
    for col in ["Domain", "Domain Name", "domain", "domain_name"]:
        if col in df.columns:
            return col
    raise ValueError("No domain column found in the dataset.")

def load_labeled_csv(path: str, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    domain_col = pick_domain_column(df)
    out = pd.DataFrame({
        "domain": df[domain_col].astype(str).apply(normalize_domain),
        "label": label
    })

    # Drop empties/duplicates
    out = out[out["domain"].str.len() > 0].drop_duplicates()
    return out

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign", required=True, help="CSV path for benign")
    parser.add_argument("--malicious", required=True, help="CSV path for malicious")
    parser.add_argument("--spam", required=True, help="CSV path for spam")
    parser.add_argument("--phishing", required=True, help="CSV path for phishing")

    parser.add_argument("--model-Name", default="amahdaouy/DomURLs_BERT", help="Huggingface model name for lexical encoding")
    parser.add_argument("--hf-token", default=None, help="Huggingface token if needed")

    parser.add_argument("--out-clf", default="lexical_multiclass_clf.joblib", help="Output path for trained classifier")
    parser.add_argument("--out-meta", default="lexical_multiclass_meta.json", help="Output path for metadata (model info, etc)")

    parser.add_argument("--test-size", type=float, default=0.2, help="Test set size (fraction)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/test split and model training")
    parser.add_argument("--max-length", type=int, default=128, help="Maximum token length for domain encoding")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for domain encoding")

    args = parser.parse_args()

    frames = [
        load_labeled_csv(args.benign, "benign"),
        load_labeled_csv(args.malicious, "malicious"),
        load_labeled_csv(args.spam, "spam"),
        load_labeled_csv(args.phishing, "phishing")
    ]
    data = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["domain"])

    X_text = data["domain"].tolist()
    y = data["label"].tolist()

    encoder = DomainEncoder(
        args.model_name,
        hf_token=args.hf_token,
        max_length=args.max_length,
    )

    embs: List[np.ndarray] = []
    for i in range(0, len(X_text), args.batch_size):
        batch = X_text[i:i + args.batch_size]
        embs.append(encoder.embed_batch(batch))
    X = np.vstack(embs)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=args.test_size, 
        random_state=args.seed,
        stratify=y,
    )

    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        multi_class="multinomial",
        solver="lbfgs",
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    print(f"Accuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=list(clf.classes_)))

    joblib.dump(clf, args.out_clf)

    meta = {
        "model_name": args.model_name,
        "model_version": datetime.utcnow().isoformat() + "Z",
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "test_size": args.test_size,
        "seed": args.seed,
        "accuracy": acc,
        "classes": list(clf.classes_),
        "task": "multiclass_domain_classification",
        "uses": "DomURLs_BERT CLS embedding + Logistic Regression(multinomial)",
    }
    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

        print(f"\nSaved classifier: {args.out_clf}")
        print(f"Saved metadata: {args.out_meta}")

if __name__ == "__main__":
    main()