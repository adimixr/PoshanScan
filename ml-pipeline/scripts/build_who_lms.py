"""Rebuild src/who_lms_2006.json from the growth tables in WHO's own R package, anthro.

Download weianthro.txt, lenanthro.txt, wflanthro.txt and wfhanthro.txt into one folder from
https://github.com/WorldHealthOrganization/anthro/tree/b776d8a12b1c97369c748b561159fd2ec4f4db58/data-raw/growthstandards
then run:

    python scripts/build_who_lms.py <folder>

The data is (c) World Health Organization, licensed GPL-3.0-only, and so is the JSON this
writes. Uses only the standard library.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "src" / "who_lms_2006.json"
ANTHRO_COMMIT = "b776d8a12b1c97369c748b561159fd2ec4f4db58"
SEX_CODES = {"M": "1", "F": "2"}
DAYS_PER_MONTH = 30.4375

Row = tuple[float, float, float]  # L, M, S


def read_table(path: Path, key: str) -> dict[str, dict[float, tuple[Row, str]]]:
    """Read one WHO file as sex code -> key -> ((L, M, S), 'L' lying / 'H' standing / '')."""
    table: dict[str, dict[float, tuple[Row, str]]] = {code: {} for code in SEX_CODES.values()}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            lms = (float(row["l"]), float(row["m"]), float(row["s"]))
            table[row["sex"]][float(row[key])] = (lms, row.get("loh") or "")
    return table


def by_month(days: dict[float, tuple[Row, str]]) -> list[list[float]]:
    """Take WHO's daily rows at each completed month, 0-60, interpolating between days."""
    rows = []
    for month in range(61):
        # Lying length below 24 months, standing height from 24. Never blend the two.
        wanted = ("H", "") if month >= 24 else ("L", "")
        usable = {day: lms for day, (lms, position) in days.items() if position in wanted}
        day = min(max(month * DAYS_PER_MONTH, min(usable)), max(usable))
        low = int(day)
        high = low + 1 if day > low else low
        part = day - low
        rows.append([month, *(round(a + part * (b - a), 5) for a, b in zip(usable[low], usable[high]))])
    return rows


def by_half_cm(sizes: dict[float, tuple[Row, str]]) -> list[list[float]]:
    """Keep every 0.5 cm row. WHO lists 0.1 cm steps."""
    return [[cm, *lms] for cm, (lms, _) in sorted(sizes.items()) if (cm * 2).is_integer()]


def main(folder: Path) -> None:
    sources = {
        "wfa": (read_table(folder / "weianthro.txt", "age"), by_month),
        "lhfa": (read_table(folder / "lenanthro.txt", "age"), by_month),
        "wfl": (read_table(folder / "wflanthro.txt", "length"), by_half_cm),
        "wfh": (read_table(folder / "wfhanthro.txt", "height"), by_half_cm),
    }
    tables = {
        name: {sex: convert(table[code]) for sex, code in SEX_CODES.items()}
        for name, (table, convert) in sources.items()
    }
    payload = {
        "schema_version": "2.1.0",
        "license": "GPL-3.0-only",
        "copyright": "World Health Organization",
        "source": "WHO Child Growth Standards (2006), from data-raw/growthstandards in "
        f"https://github.com/WorldHealthOrganization/anthro at commit {ANTHRO_COMMIT}",
        "changes": "Converted to JSON by PoshanScan. Daily ages reduced to completed months, and 0.1 cm "
        "steps to 0.5 cm. See ml-pipeline/scripts/build_who_lms.py.",
        "row_format": ["key", "L", "M", "S"],
        "keys": {
            "wfa": "age in completed months, 0-60",
            "lhfa": "age in completed months, 0-60 (length below 24, standing height from 24)",
            "wfl": "length in cm, 45-110, for children under 24 months",
            "wfh": "standing height in cm, 65-120, for children from 24 months",
        },
        "tables": tables,
    }
    text = json.dumps(payload, indent=1)
    text = re.sub(r"\[\s+([^\[\]{}\"]+?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", text)
    OUTPUT.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
