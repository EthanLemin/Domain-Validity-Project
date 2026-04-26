from __future__ import annotations

from pathlib import Path
import sys
from typing import List

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from services.lexical import normalize_domain

# ---------------------------------------------------------------------------
# Header parsing
# ---------------------------------------------------------------------------

def pick_domain_column_from_header(header_cols: List[str]) -> int:
    """
    Find the domain column index from the header row.
    Tries common column name variants in priority order.
    """
    candidates = ["Domain", "Domain_Name", "Domain Name", "domain", "domain_name"]
    for name in candidates:
        if name in header_cols:
            return header_cols.index(name)
    raise ValueError(
        f"No domain column found in dataset header. "
        f"Available columns: {header_cols}"
    )


# ---------------------------------------------------------------------------
# Row-level domain extraction
# ---------------------------------------------------------------------------

def extract_domain_from_line(line: str, domain_idx: int) -> str:
    """
    Extract the domain column from a raw CSV line when naive full CSV parsing
    fails due to unquoted commas in later columns (lists, dicts, etc.).

    Assumes the domain column is early and does not itself contain commas.
    """
    line = line.rstrip("\n")

    # Split only up to the domain column index, leaving the rest in the last chunk
    parts = line.split(",", domain_idx)
    if len(parts) <= domain_idx:
        return ""

    tail = parts[domain_idx]
    domain_field = tail.split(",", 1)[0].strip()

    # Handle nan/empty
    if not domain_field or domain_field.lower() == "nan":
        return ""

    # Strip byte-string literals: b'google.com' or b"google.com"
    if domain_field.startswith("b'") and domain_field.endswith("'"):
        domain_field = domain_field[2:-1]
    elif domain_field.startswith('b"') and domain_field.endswith('"'):
        domain_field = domain_field[2:-1]

    # Strip surrounding quotes
    if (domain_field.startswith("'") and domain_field.endswith("'")) or \
       (domain_field.startswith('"') and domain_field.endswith('"')):
        domain_field = domain_field[1:-1]

    # Strip trailing dot (common in DNS datasets: google.com.)
    domain_field = domain_field.strip().strip(".")

    return normalize_domain(domain_field)


# ---------------------------------------------------------------------------
# CSV loader
# ---------------------------------------------------------------------------

def load_domains_from_csv(
    path: Path,
    domain_column: str = "domain",
    encoding: str = "utf-8",
) -> list[str]:
    """
    Load and clean domains from a potentially malformed CSV.

    Args:
        path:          Path to the CSV file.
        domain_column: Expected column header name (used as a hint, but
                       pick_domain_column_from_header also tries common variants).
        encoding:      File encoding (tries utf-8, falls back to latin-1).

    Returns:
        List of valid, normalized, deduplicated domain strings.
    """
    domains: list[str] = []
    skipped = 0
    sample_failures: list[tuple[str, str]] = []

    try:
        raw = path.read_text(encoding=encoding)
    except UnicodeDecodeError:
        print(f"  [{path.name}] UTF-8 decode failed, falling back to latin-1.")
        raw = path.read_text(encoding="latin-1")

    lines = raw.splitlines()
    if not lines:
        return []

    # Parse header
    header_cols = lines[0].rstrip("\n").split(",")
    domain_idx = pick_domain_column_from_header(header_cols)

    for line in lines[1:]:
        if not line.strip():
            continue

        # Capture raw field for failure diagnostics
        parts = line.rstrip("\n").split(",", domain_idx)
        raw_domain = ""
        if len(parts) > domain_idx:
            raw_domain = parts[domain_idx].split(",", 1)[0].strip()

        norm = extract_domain_from_line(line, domain_idx)
        if norm:
            domains.append(norm)
        else:
            skipped += 1
            if len(sample_failures) < 8:
                sample_failures.append((raw_domain[:120], line[:200]))

    if skipped:
        print(f"  [{path.name}] Skipped {skipped} unparseable rows.")
        if sample_failures:
            print(f"  [{path.name}] Sample failures:")
            for raw, ln in sample_failures:
                print(f"    raw_domain='{raw}' | line='{ln}'")

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for d in domains:
        if d not in seen:
            seen.add(d)
            unique.append(d)

    print(f"  [{path.name}] {len(unique):,} unique valid domains loaded ({skipped:,} skipped).")
    return unique