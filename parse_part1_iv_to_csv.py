import re
from pathlib import Path

import pandas as pd


INPUT_PATH = Path("saves/part1.iv")
OUTPUT_PATH = Path("saves/part1_cleaned.csv")

# Exact output column names requested
COLUMNS = [
    "PEDOT-HTL (L1)>>thickness",
    "PEDOT-HTL (L1)>>band gap",
    "PEDOT-HTL (L1)>>electron affinity",
    "N-CS2AgBiBr6 (L2)>>thickness",
    "N-CS2AgBiBr6 (L2)>>band gap",
    "N-CS2AgBiBr6 (L2)>>electron affinity",
    "P-CsPb(I0.6Br0.4)3 (L3)>>thickness",
    "P-CsPb(I0.6Br0.4)3 (L3)>>band gap",
    "P-CsPb(I0.6Br0.4)3 (L3)>>electron affinity",
    "Voc",
    "Jsc",
    "FF",
    "eta",
    "V_MPP",
    "J_MPP",
]

PARAMETER_LABELS = COLUMNS[:9]
METRIC_LABELS = COLUMNS[9:]

# Generic floating-point pattern (supports scientific notation)
FLOAT_RE = r"([+-]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][+-]?\d+)?)"


def read_text_with_fallback(path: Path) -> str:
    """Read SCAPS output text using robust encoding fallbacks."""
    for enc in ("utf-8", "iso-8859-1", "cp1252"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    # Final fallback: replace undecodable bytes
    return path.read_text(encoding="utf-8", errors="replace")


def extract_parameter(block: str, label: str) -> float | None:
    """Extract one batch parameter value from a simulation block."""
    pattern = re.compile(
        re.escape(label) + r"\[[^\]]*\]\s*:\s*" + FLOAT_RE,
        flags=re.IGNORECASE,
    )
    match = pattern.search(block)
    return float(match.group(1)) if match else None


def extract_metric(block: str, label: str) -> float | None:
    """Extract one IV summary metric from a simulation block."""
    pattern = re.compile(r"\b" + re.escape(label) + r"\s*=\s*" + FLOAT_RE)
    match = pattern.search(block)
    return float(match.group(1)) if match else None


def split_simulation_blocks(text: str) -> list[str]:
    """Split full file into SCAPS simulation blocks."""
    parts = re.split(
        r"(?=SCAPS\s+\d+\.\d+\.\d+\s+ELIS-UGent:\s+Version\s+.*?\nSimulation of I-V curves)",
        text,
        flags=re.DOTALL,
    )
    return [p for p in parts if "**Batch parameters**" in p and "solar cell parameters deduced" in p]


def parse_scaps_iv(path: Path) -> pd.DataFrame:
    text = read_text_with_fallback(path)
    blocks = split_simulation_blocks(text)

    records: list[dict[str, float | None]] = []
    for block in blocks:
        row: dict[str, float | None] = {}

        for label in PARAMETER_LABELS:
            row[label] = extract_parameter(block, label)

        for label in METRIC_LABELS:
            row[label] = extract_metric(block, label)

        records.append(row)

    df = pd.DataFrame(records)

    # Guarantee requested column order, even if some values are missing
    if df.empty:
        df = pd.DataFrame(columns=COLUMNS)
    else:
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[COLUMNS]

    return df


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    df = parse_scaps_iv(INPUT_PATH)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Parsed rows: {len(df)}")
    print(f"Saved CSV: {OUTPUT_PATH}")
    print("Columns:")
    for col in df.columns:
        print(f" - {col}")


if __name__ == "__main__":
    main()
