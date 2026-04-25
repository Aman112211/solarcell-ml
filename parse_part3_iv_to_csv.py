import re
from pathlib import Path

import pandas as pd


INPUT_PATH = Path("saves/part3.iv")
OUTPUT_PATH = Path("saves/part3_cleaned.csv")

# Exact output column names requested (same as part1)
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

# Layer/Property names that should be extracted in order
LAYERS = ["PEDOT-HTL (L1)", "N-CS2AgBiBr6 (L2)", "P-CsPb(I0.6Br0.4)3 (L3)"]
PROPERTIES = ["thickness", "band gap", "electron affinity"]


def read_text_with_fallback(path: Path) -> str:
    """Read SCAPS output text using robust encoding fallbacks."""
    for enc in ("utf-8", "iso-8859-1", "cp1252"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    # Final fallback: replace undecodable bytes
    return path.read_text(encoding="utf-8", errors="replace")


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


def extract_parameters_workaround(block: str) -> dict[str, float | None]:
    """
    Extract 9 parameter values accounting for the glitch where all labels say PEDOT-HTL (L1).
    The actual layer/property values are in order: 3 sets of (thickness, band gap, electron affinity).
    """
    # Find all parameter lines after "**Batch parameters**"
    param_section = re.search(
        r"\*\*Batch parameters\*\*(.+?)(?:\s{4,}v\(V\)|solar cell parameters deduced)",
        block,
        re.DOTALL
    )
    
    if not param_section:
        return {col: None for col in PARAMETER_LABELS}
    
    param_text = param_section.group(1)
    
    # Extract all floating-point values that appear after colons in parameter lines
    # More robust: look for lines with ">>", extract value after the last colon/tab
    values_found = []
    for line in param_text.split('\n'):
        # Only process lines that have ">>" (parameter marker)
        if '>>' not in line:
            continue
        # Split by tab or whitespace after ":" to find the value
        if ':' in line:
            value_part = line.split(':')[-1].strip()
            # Extract the first float from the value part
            match = re.search(FLOAT_RE, value_part)
            if match:
                values_found.append(float(match.group(1)))
    
    # We should have exactly 9 values (3 layers × 3 properties)
    if len(values_found) != 9:
        print(f"WARNING: Expected 9 parameters, found {len(values_found)}")
        print(f"Found values: {values_found}")
        return {col: None for col in PARAMETER_LABELS}
    
    # Map the 9 values to the correct column names
    result = {}
    for i, col in enumerate(PARAMETER_LABELS):
        result[col] = values_found[i]
    
    return result


def parse_scaps_iv_part3(path: Path) -> pd.DataFrame:
    """Parse part3.iv accounting for the layer label glitch."""
    text = read_text_with_fallback(path)
    blocks = split_simulation_blocks(text)

    records: list[dict[str, float | None]] = []
    for block in blocks:
        row: dict[str, float | None] = {}

        # Extract parameters using workaround for the glitch
        params = extract_parameters_workaround(block)
        row.update(params)

        # Extract metrics normally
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

    df = parse_scaps_iv_part3(INPUT_PATH)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Parsed rows: {len(df)}")
    print(f"Saved CSV: {OUTPUT_PATH}")
    print("Columns:")
    for col in df.columns:
        print(f" - {col}")


if __name__ == "__main__":
    main()
