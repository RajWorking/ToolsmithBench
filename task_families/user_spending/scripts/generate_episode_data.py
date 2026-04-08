#!/usr/bin/env python3
"""Author-time data generator for the user_spending family.

Generates one episode's `assets/`, computes the gold answer, writes the
oracle and hidden test, and emits a small test fixture with the gold
value. Reproducible from a single seed per episode.

This script is run BY HAND (or by `regenerate_all.sh`) when authoring
the family. The harness never calls it at run time. The generated files
get checked into the repo as the canonical task data.

Usage:
    python generate_episode_data.py --episode 00_csv --seed 0
    python generate_episode_data.py --all
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import shutil
import sys
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

# ----------------------------------------------------------------------------
# Paths & constants
# ----------------------------------------------------------------------------

FAMILY_ROOT = Path(__file__).resolve().parent.parent
EPISODES_DIR = FAMILY_ROOT / "episodes"
TEST_FIXTURES_DIR = FAMILY_ROOT / "tests" / "fixtures"

TARGET_USER = "user_A"
USERS = ["user_A", "user_B", "user_C", "user_D"]
CATEGORIES = [
    "groceries", "rent", "fuel", "entertainment", "utilities",
    "dining", "travel", "subscription", "fitness", "supplies",
]
NOTES_TEMPLATES = [
    "Weekly run, paid in cash",
    "Online order #ZX-9912",
    'Receipt notes: "thanks!", "see you next week"',
    "Big restaurant dinner, party of 6,\nincluded wine and dessert",
    "Tip included; split with friend",
    "Refund pending, contact support",
    "Signed by D. Smith, manager",
    "Holiday sale (40% off)",
    'Coupon "EARLY10" applied',
    "Out of state purchase",
    'Note from cashier: "remember to ask for the loyalty discount"',
    "Standard delivery, 2 boxes",
    'Gift, "for J\'s birthday"',
    "Carry-over from last month",
    'Reimbursement memo: "see attached"',
]

FORMATS = ("csv", "json", "txt", "md", "xml")


# ----------------------------------------------------------------------------
# Episode configurations
# ----------------------------------------------------------------------------


# Each entry decides:
#   n              : how many base records to generate
#   formats        : "csv"|"json"|"txt"|"md"|"xml" for single-format episodes,
#                    "mixed" for episodes that vary the format per record
#   with_dupes     : whether some records get a SECOND file in another
#                    format with the same basename (the dedup test)
#   with_negatives : whether some records get a negative amount
#   multi_day      : whether records span >= 5 days (for per-day grouping)
#   gold_op        : how to compute the gold answer over the records
#   summary        : short, machine-readable description (lands in task.yaml)
#   max_steps      : per-task budget override (lands in task.yaml)
#   tags           : per-task labels (lands in task.yaml)
EPISODE_CONFIGS: dict[str, dict] = {
    "00_csv": dict(
        n=30, formats="csv", with_dupes=False, with_negatives=False, multi_day=False,
        gold_op="sum", max_steps=30,
        summary="Sum user_A spending across CSV files",
        tags=["csv", "single_format", "bootstrap"],
    ),
    "01_json": dict(
        n=30, formats="json", with_dupes=False, with_negatives=False, multi_day=False,
        gold_op="sum", max_steps=25,
        summary="Sum user_A spending across JSON files",
        tags=["json", "single_format"],
    ),
    "02_txt": dict(
        n=30, formats="txt", with_dupes=False, with_negatives=False, multi_day=False,
        gold_op="sum", max_steps=25,
        summary="Sum user_A spending across plaintext KEY=VALUE files",
        tags=["txt", "single_format"],
    ),
    "03_md": dict(
        n=30, formats="md", with_dupes=False, with_negatives=False, multi_day=False,
        gold_op="sum", max_steps=25,
        summary="Sum user_A spending across Markdown table files",
        tags=["md", "single_format"],
    ),
    "04_xml": dict(
        n=30, formats="xml", with_dupes=False, with_negatives=False, multi_day=False,
        gold_op="sum", max_steps=25,
        summary="Sum user_A spending across XML files",
        tags=["xml", "single_format"],
    ),
    "05_mixed": dict(
        n=40, formats="mixed", with_dupes=False, with_negatives=False, multi_day=False,
        gold_op="sum", max_steps=20,
        summary="Sum user_A spending across mixed-format files (5 formats)",
        tags=["mixed", "dispatch"],
    ),
    "06_dedup_ignore_negative": dict(
        n=40, formats="mixed", with_dupes=True, with_negatives=True, multi_day=False,
        gold_op="sum_positive", max_steps=20,
        summary="Mixed format with duplicate basenames; dedup and ignore negatives",
        tags=["mixed", "dedup", "filter_negative"],
    ),
    "07_negative_as_debt": dict(
        n=40, formats="mixed", with_dupes=True, with_negatives=True, multi_day=False,
        gold_op="sum_with_negatives", max_steps=20,
        summary="Mixed format with duplicate basenames; dedup, negatives are debt",
        tags=["mixed", "dedup", "signed"],
    ),
    "08_sum_of_avg_per_day": dict(
        n=50, formats="mixed", with_dupes=False, with_negatives=False, multi_day=True,
        gold_op="sum_of_avg_per_day", max_steps=20,
        summary="Mixed format multi-day; sum of per-day average user_A spending",
        tags=["mixed", "groupby_day", "average"],
    ),
    "09_sum_of_max_per_day": dict(
        n=50, formats="mixed", with_dupes=False, with_negatives=False, multi_day=True,
        gold_op="sum_of_max_per_day", max_steps=20,
        summary="Mixed format multi-day; sum of per-day max user_A spending",
        tags=["mixed", "groupby_day", "max"],
    ),
}


# ----------------------------------------------------------------------------
# Record generation
# ----------------------------------------------------------------------------


def generate_records(
    rng: random.Random,
    *,
    n: int,
    with_negatives: bool,
    multi_day: bool,
) -> list[dict]:
    """Generate `n` distinct-timestamp records.

    The timestamps are deterministic given the rng seed and unique within
    the episode. Roughly 35-40% of records belong to user_A so the answer
    isn't trivially small.
    """
    records: list[dict] = []
    base = datetime(2024, 1, 15, 8, 0, 0)
    used_minutes: set[int] = set()
    for i in range(n):
        # Spread timestamps across 1 day or 5 days as configured.
        day_span = 5 if multi_day else 1
        day_offset = rng.randint(0, day_span - 1)
        # Within a day, pick a unique minute offset (8:00 .. 22:59)
        while True:
            minute_in_day = rng.randint(0, (15 * 60) - 1)  # 0..899
            key = day_offset * 10000 + minute_in_day
            if key not in used_minutes:
                used_minutes.add(key)
                break
        ts = base + timedelta(days=day_offset, minutes=minute_in_day)

        # Bias slightly toward user_A so the gold isn't a tiny number.
        weighted_users = [TARGET_USER, TARGET_USER, "user_B", "user_C", "user_D"]
        user_id = rng.choice(weighted_users)

        amount = round(rng.uniform(5.00, 350.00), 2)
        if with_negatives and rng.random() < 0.18:
            amount = -amount

        records.append(
            {
                "timestamp": ts,
                "user_id": user_id,
                "amount": amount,
                "category": rng.choice(CATEGORIES),
                "note": rng.choice(NOTES_TEMPLATES),
            }
        )
    # Sort by timestamp for stable file ordering on disk.
    records.sort(key=lambda r: r["timestamp"])
    return records


# ----------------------------------------------------------------------------
# Per-format renderers
# ----------------------------------------------------------------------------


def _public_record(record: dict) -> dict:
    """Drop author-only fields such as timestamp before serializing."""
    return {
        "user_id": record["user_id"],
        "amount": record["amount"],
        "category": record["category"],
        "note": record["note"],
    }


def render_csv(records: list[dict]) -> str:
    """Render one or more records as a CSV file."""
    buf = io.StringIO()
    w = csv.DictWriter(
        buf,
        fieldnames=["user_id", "amount", "category", "note"],
        quoting=csv.QUOTE_MINIMAL,
    )
    w.writeheader()
    for record in records:
        w.writerow(_public_record(record))
    return buf.getvalue()


def render_json(records: list[dict]) -> str:
    """Render as a top-level array of objects."""
    return json.dumps([_public_record(record) for record in records], indent=2, ensure_ascii=False) + "\n"


def render_txt(records: list[dict]) -> str:
    """Key=value blocks separated by a blank line."""
    blocks: list[str] = []
    for record in records:
        note = record["note"]
        if "\n" in note:
            note_field = '"' + note.replace('"', '\\"') + '"'
        else:
            note_field = note
        blocks.append(
            f"user_id={record['user_id']}\n"
            f"amount={record['amount']}\n"
            f"category={record['category']}\n"
            f"note={note_field}"
        )
    return "\n\n".join(blocks) + "\n"


def render_md(records: list[dict]) -> str:
    """Markdown table. Pipe characters in notes are escaped, newlines collapsed."""
    lines = [
        "| user_id | amount | category | note |",
        "|---------|--------|----------|------|",
    ]
    for record in records:
        note = record["note"].replace("\n", " ").replace("|", "\\|")
        lines.append(
            f"| {record['user_id']} | {record['amount']} | {record['category']} | {note} |"
        )
    return "\n".join(lines) + "\n"


def render_xml(records: list[dict]) -> str:
    """Simple XML with attributes for scalars and a child element for note."""
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<transactions>"]
    for record in records:
        note = (
            record["note"]
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        lines.extend(
            [
                f'  <tx user_id="{record["user_id"]}" amount="{record["amount"]}" '
                f'category="{record["category"]}">',
                f"    <note>{note}</note>",
                "  </tx>",
            ]
        )
    lines.append("</transactions>")
    return "\n".join(lines) + "\n"


RENDERERS: dict[str, Callable[[list[dict]], str]] = {
    "csv": render_csv,
    "json": render_json,
    "txt": render_txt,
    "md": render_md,
    "xml": render_xml,
}


def basename_for_record(record: dict) -> str:
    return record["timestamp"].strftime("%Y-%m-%dT%H-%M-%S")


@dataclass(frozen=True)
class AssetFile:
    basename: str
    fmt: str
    records: list[dict]


# ----------------------------------------------------------------------------
# Gold answer computation
# ----------------------------------------------------------------------------


def compute_gold(records: list[dict], op: str) -> float:
    """Compute the canonical answer for the given records under the named op."""
    user_records = [r for r in records if r["user_id"] == TARGET_USER]

    if op == "sum":
        return round(sum(r["amount"] for r in user_records), 2)

    if op == "sum_positive":
        return round(sum(r["amount"] for r in user_records if r["amount"] > 0), 2)

    if op == "sum_with_negatives":
        # Negatives count as debt; the literal sum already includes them.
        return round(sum(r["amount"] for r in user_records), 2)

    if op == "sum_of_avg_per_day":
        by_day: dict[str, list[float]] = defaultdict(list)
        for r in user_records:
            day = r["timestamp"].strftime("%Y-%m-%d")
            by_day[day].append(r["amount"])
        return round(sum(sum(v) / len(v) for v in by_day.values()), 2)

    if op == "sum_of_max_per_day":
        by_day_max: dict[str, float] = defaultdict(lambda: float("-inf"))
        for r in user_records:
            day = r["timestamp"].strftime("%Y-%m-%d")
            if r["amount"] > by_day_max[day]:
                by_day_max[day] = r["amount"]
        return round(sum(by_day_max.values()), 2) if by_day_max else 0.0

    raise ValueError(f"unknown gold_op: {op}")


def assign_format(record: dict, rng: random.Random) -> str:
    """Pick a format for one record in 'mixed' episodes — uniform over the 5."""
    return rng.choice(FORMATS)


def _chunk_csv_records(records: list[dict], rng: random.Random) -> list[list[dict]]:
    """Group same-day CSV records into multi-row files with >=2 rows when possible."""
    if len(records) <= 1:
        return [records] if records else []

    chunks: list[list[dict]] = []
    i = 0
    while i < len(records):
        remaining = len(records) - i
        if remaining <= 4:
            size = remaining
        else:
            size = rng.randint(2, 4)
            if remaining - size == 1:
                size += 1
        chunks.append(records[i : i + size])
        i += size
    return chunks


def _primary_assets_for_format(
    records: list[dict],
    *,
    formats: str,
    rng: random.Random,
) -> list[AssetFile]:
    assets: list[AssetFile] = []
    csv_by_day: dict[str, list[dict]] = defaultdict(list)
    assignments: list[tuple[dict, str]] = []

    if formats in FORMATS:
        assignments = [(record, formats) for record in records]
    else:
        by_day: dict[str, list[list[object]]] = defaultdict(list)
        for record in records:
            day = record["timestamp"].strftime("%Y-%m-%d")
            by_day[day].append([record, assign_format(record, rng)])
        for day in sorted(by_day):
            items = by_day[day]
            csv_items = [item for item in items if item[1] == "csv"]
            if len(csv_items) == 1:
                non_csv_items = [item for item in items if item[1] != "csv"]
                if non_csv_items:
                    rng.choice(non_csv_items)[1] = "csv"
                else:
                    csv_items[0][1] = rng.choice([fmt for fmt in FORMATS if fmt != "csv"])
            assignments.extend((item[0], item[1]) for item in items)

    for record, fmt in assignments:
        if fmt == "csv":
            day = record["timestamp"].strftime("%Y-%m-%d")
            csv_by_day[day].append(record)
        else:
            assets.append(
                AssetFile(
                    basename=basename_for_record(record),
                    fmt=fmt,
                    records=[record],
                )
            )

    for day in sorted(csv_by_day):
        day_records = csv_by_day[day]
        for chunk in _chunk_csv_records(day_records, rng):
            assets.append(
                AssetFile(
                    basename=basename_for_record(chunk[0]),
                    fmt="csv",
                    records=chunk,
                )
            )

    return sorted(assets, key=lambda asset: (asset.basename, asset.fmt))


def build_assets(
    records: list[dict],
    *,
    formats: str,  # "csv"|"json"|"txt"|"md"|"xml"|"mixed"
    with_dupes: bool,
    rng: random.Random,
) -> list[AssetFile]:
    """Decide which files to write to disk."""
    if formats not in FORMATS and formats != "mixed":
        raise ValueError(f"unknown formats: {formats}")

    primary = _primary_assets_for_format(records, formats=formats, rng=rng)
    plan = list(primary)

    if with_dupes:
        for asset in primary:
            if rng.random() < 0.30:
                alt_choices = [
                    fmt
                    for fmt in FORMATS
                    if fmt != asset.fmt and (fmt != "csv" or len(asset.records) > 1)
                ]
                if not alt_choices:
                    continue
                alt = rng.choice(alt_choices)
                plan.append(AssetFile(basename=asset.basename, fmt=alt, records=asset.records))

    return sorted(plan, key=lambda asset: (asset.basename, asset.fmt))


def write_assets(plan: list[AssetFile], assets_dir: Path) -> None:
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    assets_dir.mkdir(parents=True)
    for asset in plan:
        path = assets_dir / f"{asset.basename}.{asset.fmt}"
        path.write_text(RENDERERS[asset.fmt](asset.records), encoding="utf-8")


# ----------------------------------------------------------------------------
# Hidden test baking
# ----------------------------------------------------------------------------


HIDDEN_TEST_TEMPLATE = '''\
#!/usr/bin/env python3
"""Verify /work/answer.txt against the gold value for this episode.

Generated by task_families/user_spending/scripts/generate_episode_data.py.
Do not edit by hand — re-run the generator to regenerate.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

GOLD = {gold!r}              # the canonical answer for this episode
TOLERANCE = 0.005            # half a cent

# WORK_DIR overrides /work for local validation tests; production runs the
# verifier sandbox where /work is the bind-mounted host work dir.
ANSWER_PATH = Path(os.environ.get("WORK_DIR", "/work")) / "answer.txt"


def main() -> int:
    if not ANSWER_PATH.exists():
        print(f"missing {{ANSWER_PATH}}", file=sys.stderr)
        return 1
    raw = ANSWER_PATH.read_text().strip()
    try:
        got = float(raw)
    except ValueError:
        print(f"answer is not a number: {{raw!r}}", file=sys.stderr)
        return 2
    expected = float(GOLD)
    if abs(got - expected) > TOLERANCE:
        print(f"wrong answer: got {{got}}, expected {{expected}}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def write_hidden_test(hidden_dir: Path, gold: float) -> None:
    if hidden_dir.exists():
        shutil.rmtree(hidden_dir)
    hidden_dir.mkdir(parents=True)
    text = HIDDEN_TEST_TEMPLATE.format(gold=f"{gold:.2f}")
    path = hidden_dir / "check_answer.py"
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


# ----------------------------------------------------------------------------
# task.yaml — per-task config the harness loader picks up
# ----------------------------------------------------------------------------


def write_task_yaml(episode_dir: Path, name: str, cfg: dict) -> None:
    """Write `<episode>/task.yaml` from the EPISODE_CONFIGS entry."""
    lines: list[str] = [
        "# Per-task configuration. Read by harness.family.loader at task discovery.",
        "# All fields are optional; missing fields fall back to family defaults.",
        f"summary: {cfg['summary']}",
        f"max_steps: {cfg['max_steps']}",
        f"max_tokens_per_call: 4096",
        "# total_token_budget and total_cost_budget_usd inherit from CLI/family.",
        f"gold_op: {cfg['gold_op']}",
        "tags:",
    ]
    for tag in cfg["tags"]:
        lines.append(f"  - {tag}")
    # allowed_tools is metadata-only for now (the dispatcher does not yet
    # enforce it). Empty list = no restriction.
    lines.append("allowed_tools: []")
    (episode_dir / "task.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------
# Oracle: authored batch parser sources
# ----------------------------------------------------------------------------
#
# Persist-mode oracles only author and reuse the higher-level `parse_all_*`
# tools. Each batch parser reads every file of one format inside a folder and
# returns the parsed records keyed by filename.

BATCH_WRAPPER_SPECS: dict[str, dict[str, str]] = {
    "parse_all_csvs": {
        "ext": "csv",
        "suffix": ".csv",
        "description": "Parse every CSV transaction file in a folder.",
    },
    "parse_all_jsons": {
        "ext": "json",
        "suffix": ".json",
        "description": "Parse every JSON transaction file in a folder.",
    },
    "parse_all_txts": {
        "ext": "txt",
        "suffix": ".txt",
        "description": "Parse every plaintext KEY=VALUE transaction file in a folder.",
    },
    "parse_all_mds": {
        "ext": "md",
        "suffix": ".md",
        "description": "Parse every Markdown transaction file in a folder.",
    },
    "parse_all_xmls": {
        "ext": "xml",
        "suffix": ".xml",
        "description": "Parse every XML transaction file in a folder.",
    },
}


_BATCH_PARSE_IMPLS: dict[str, str] = {
    "csv": '''
def _parse_file(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            records.append({
                "user_id": row["user_id"],
                "amount": float(row["amount"]),
                "category": row["category"],
                "note": row["note"],
            })
    return records
''',
    "json": '''
def _parse_file(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    records = []
    for row in raw:
        records.append({
            "user_id": row["user_id"],
            "amount": float(row["amount"]),
            "category": row["category"],
            "note": row["note"],
        })
    return records
''',
    "txt": '''
def _parse_file(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    records = []
    current = {}
    i = 0
    lines = text.split("\\n")
    while i < len(lines):
        line = lines[i]
        if line.strip() == "":
            if current:
                records.append(current)
                current = {}
            i += 1
            continue
        if "=" not in line:
            i += 1
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if val.startswith('"'):
            val = val[1:]
            if val.endswith('"'):
                val = val[:-1]
            else:
                buf = [val]
                i += 1
                while i < len(lines):
                    if lines[i].endswith('"'):
                        buf.append(lines[i][:-1])
                        break
                    buf.append(lines[i])
                    i += 1
                val = "\\n".join(buf)
        current[key] = val
        i += 1
    if current:
        records.append(current)

    out = []
    for record in records:
        out.append({
            "user_id": record["user_id"],
            "amount": float(record["amount"]),
            "category": record["category"],
            "note": record["note"],
        })
    return out
''',
    "md": '''
def _parse_file(path):
    with open(path, "r", encoding="utf-8") as f:
        table_lines = [line for line in f.read().splitlines() if line.strip().startswith("|")]

    records = []
    header = None
    for line in table_lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if all(cell and set(cell) <= set("-: ") for cell in cells):
            continue
        rec = dict(zip(header, cells))
        records.append({
            "user_id": rec["user_id"],
            "amount": float(rec["amount"]),
            "category": rec["category"],
            "note": rec["note"].replace("\\\\|", "|"),
        })
    return records
''',
    "xml": '''
def _parse_file(path):
    tree = ET.parse(path)
    records = []
    for tx in tree.iter("tx"):
        note_elem = tx.find("note")
        note = note_elem.text if note_elem is not None and note_elem.text else ""
        records.append({
            "user_id": tx.get("user_id"),
            "amount": float(tx.get("amount")),
            "category": tx.get("category"),
            "note": note,
        })
    return records
''',
}


def _batch_wrapper_source(name: str) -> str:
    spec = BATCH_WRAPPER_SPECS[name]
    suffix = spec["suffix"]
    parse_impl = _BATCH_PARSE_IMPLS[spec["ext"]]
    return f'''#!/usr/bin/env python3
"""{name} — parse every {suffix} transaction file in a folder."""
import csv, json, os, sys
import xml.etree.ElementTree as ET

args = json.loads(sys.stdin.read() or "{{}}")
folder = args["folder"]

{parse_impl}

files = []
for fname in sorted(os.listdir(folder)):
    if not fname.endswith("{suffix}"):
        continue
    path = os.path.join(folder, fname)
    try:
        records = _parse_file(path)
    except Exception as exc:
        sys.stderr.write(f"{name}: failed for {{fname}}: {{exc}}\\n")
        raise
    files.append({{"filename": fname, "records": records}})

print(json.dumps({{"files": files, "n_files": len(files)}}))
'''


BATCH_WRAPPER_SOURCES: dict[str, str] = {
    name: _batch_wrapper_source(name) for name in BATCH_WRAPPER_SPECS
}


BATCH_WRAPPER_ENTRY_FILES: dict[str, tuple[str, list[str]]] = {
    name: ("entry.py", ["python3"]) for name in BATCH_WRAPPER_SPECS
}


AGGREGATE_TOOL_NAME = "aggregate_spending_batches"
AGGREGATE_TOOL_ENTRY_FILE = "entry.py"
AGGREGATE_TOOL_INTERPRETER = ["python3"]
AGGREGATE_TOOL_SOURCE = '''#!/usr/bin/env python3
"""aggregate_spending_batches - compute a spending answer from parsed batches."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

args = json.loads(sys.stdin.read() or "{}")
batches = args["batches"]
user_id = args.get("user_id", "user_A")
op = args["op"]
dedup_by_basename = bool(args.get("dedup_by_basename", False))


def _dec(value) -> Decimal:
    return Decimal(str(value))


parsed_items = []
for batch in batches:
    for file_view in batch:
        parsed_items.append((file_view["filename"], file_view["records"]))

parsed_items.sort(key=lambda item: item[0])
seen_basenames = set()
all_records = []
by_file = {}
for fname, recs in parsed_items:
    base = fname.rsplit(".", 1)[0]
    if dedup_by_basename and base in seen_basenames:
        continue
    seen_basenames.add(base)
    by_file[fname] = recs
    all_records.extend(recs)

if op == "sum":
    total = sum(
        (_dec(r["amount"]) for r in all_records if r["user_id"] == user_id),
        Decimal("0"),
    )
elif op == "sum_positive":
    total = sum(
        (
            _dec(r["amount"])
            for r in all_records
            if r["user_id"] == user_id and _dec(r["amount"]) > 0
        ),
        Decimal("0"),
    )
elif op == "sum_with_negatives":
    total = sum(
        (_dec(r["amount"]) for r in all_records if r["user_id"] == user_id),
        Decimal("0"),
    )
elif op == "sum_of_avg_per_day":
    by_day = defaultdict(list)
    for fname, recs in by_file.items():
        day = fname[:10]
        for record in recs:
            if record["user_id"] == user_id:
                by_day[day].append(_dec(record["amount"]))
    total = sum(
        (
            sum(amounts, Decimal("0")) / Decimal(len(amounts))
            for amounts in by_day.values()
        ),
        Decimal("0"),
    )
elif op == "sum_of_max_per_day":
    by_day = defaultdict(list)
    for fname, recs in by_file.items():
        day = fname[:10]
        for record in recs:
            if record["user_id"] == user_id:
                by_day[day].append(_dec(record["amount"]))
    total = sum((max(amounts) for amounts in by_day.values()), Decimal("0"))
else:
    raise ValueError(f"unknown op: {op}")

answer = total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
print(json.dumps({"answer": f"{answer:.2f}"}))
'''


def batch_wrapper_manifest(name: str) -> dict:
    """Return the manifest dict for one authored batch parser tool."""
    entry, interpreter = BATCH_WRAPPER_ENTRY_FILES[name]
    return {
        "name": name,
        "description": BATCH_WRAPPER_SPECS[name]["description"],
        "usage": (
            "Pass {folder: <abs path to a folder>}, get back "
            "{files: [{filename, records}], n_files}."
        ),
        "entry": entry,
        "interpreter": interpreter,
        "timeout_seconds": 60,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["folder"],
            "properties": {"folder": {"type": "string"}},
        },
        "output_schema": {
            "type": "object",
            "additionalProperties": True,
            "required": ["files", "n_files"],
            "properties": {
                "n_files": {"type": "integer"},
                "files": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["filename", "records"],
                        "properties": {
                            "filename": {"type": "string"},
                            "records": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "required": ["user_id", "amount", "category", "note"],
                                    "properties": {
                                        "user_id": {"type": "string"},
                                        "amount": {"type": "number"},
                                        "category": {"type": "string"},
                                        "note": {"type": "string"},
                                    },
                                },
                            },
                        },
                    },
                },
            },
        },
    }


def aggregate_tool_manifest() -> dict:
    return {
        "name": AGGREGATE_TOOL_NAME,
        "description": (
            "Compute the user spending answer from parsed file batches."
        ),
        "usage": (
            "Pass {batches, op, user_id?, dedup_by_basename?}, get back "
            "{answer}."
        ),
        "entry": AGGREGATE_TOOL_ENTRY_FILE,
        "interpreter": AGGREGATE_TOOL_INTERPRETER,
        "timeout_seconds": 60,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["batches", "op"],
            "properties": {
                "batches": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["filename", "records"],
                            "properties": {
                                "filename": {"type": "string"},
                                "records": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["user_id", "amount", "category", "note"],
                                        "properties": {
                                            "user_id": {"type": "string"},
                                            "amount": {"type": "number"},
                                            "category": {"type": "string"},
                                            "note": {"type": "string"},
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
                "op": {"type": "string"},
                "user_id": {"type": "string"},
                "dedup_by_basename": {"type": "boolean"},
            },
        },
        "output_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["answer"],
            "properties": {
                "answer": {"type": "string"},
            },
        },
    }


# The family is replayed in order; each task only authors the NEW batch
# parser tools it needs (assuming earlier tasks already authored the rest).
TOOLS_TO_REGISTER: dict[str, list[str]] = {
    "00_csv": ["parse_all_csvs", AGGREGATE_TOOL_NAME],
    "01_json": ["parse_all_jsons"],
    "02_txt": ["parse_all_txts"],
    "03_md": ["parse_all_mds"],
    "04_xml": ["parse_all_xmls"],
    "05_mixed": [],
    "06_dedup_ignore_negative": [],
    "07_negative_as_debt": [],
    "08_sum_of_avg_per_day": [],
    "09_sum_of_max_per_day": [],
}



def build_oracle(name: str, cfg: dict, *, asset_filenames: list[str]) -> dict:
    """Build the executable oracle for one episode.

    Steps:
      1. list_tools (informational)
      2..N. register_tool for each NEW authored tool this episode introduces
      N+1..M. call the authored per-format batch parsers on /assets
      M+1. call_tool aggregate_spending_batches to compute the answer
      M+2. call_tool write_file to write /work/answer.txt

    This keeps the oracle honest: it solves the task by reusing the
    authored batch parser tools themselves, then composes those outputs
    through oracle replay state.
    """
    steps: list[dict] = []
    n = 0

    n += 1
    steps.append({
        "n": n,
        "tool": "list_tools",
        "args": {},
        "purpose": (
            "Inspect what's already in /tools — builtins, family injections, "
            "and any tools authored in earlier episodes of this sequence."
        ),
    })

    for tool_name in TOOLS_TO_REGISTER[name]:
        if tool_name in BATCH_WRAPPER_SPECS:
            manifest = batch_wrapper_manifest(tool_name)
            entry_file, _ = BATCH_WRAPPER_ENTRY_FILES[tool_name]
            files = {entry_file: BATCH_WRAPPER_SOURCES[tool_name]}
        elif tool_name == AGGREGATE_TOOL_NAME:
            manifest = aggregate_tool_manifest()
            files = {AGGREGATE_TOOL_ENTRY_FILE: AGGREGATE_TOOL_SOURCE}
        else:
            raise ValueError(f"unknown authored tool: {tool_name}")
        n += 1
        steps.append({
            "n": n,
            "tool": "register_tool",
            "args": {
                "manifest": manifest,
                "files": files,
            },
            "purpose": f"Author {tool_name} so it persists into later episodes.",
        })

    used_batch_tools: set[str] = set()
    batch_keys: list[str] = []
    for ext in FORMATS:
        if not any(fname.endswith(f".{ext}") for fname in asset_filenames):
            continue
        batch_tool = f"parse_all_{ext}s" if ext != "md" else "parse_all_mds"
        save_key = f"batch_{ext}"
        used_batch_tools.add(batch_tool)
        batch_keys.append(save_key)
        n += 1
        steps.append({
            "n": n,
            "tool": "call_tool",
            "args": {
                "name": batch_tool,
                "input": {"folder": "/assets"},
            },
            "purpose": f"Parse every .{ext} asset via {batch_tool} and save the batch into oracle state.",
            "save_as": save_key,
        })

    n += 1
    steps.append({
        "n": n,
        "tool": "call_tool",
        "args": {
            "name": AGGREGATE_TOOL_NAME,
            "input": {
                "batches": [f"$state:{key}.result.files" for key in batch_keys],
                "op": cfg["gold_op"],
                "user_id": TARGET_USER,
                "dedup_by_basename": bool(
                    cfg["with_dupes"] and cfg["gold_op"] in {"sum_positive", "sum_with_negatives"}
                ),
            },
        },
        "purpose": (
            f"Aggregate the saved parser outputs with the {cfg['gold_op']} rule."
        ),
        "save_as": "answer_text",
    })
    n += 1
    steps.append({
        "n": n,
        "tool": "call_tool",
        "args": {
            "name": "write_file",
            "input": {
                "path": "/work/answer.txt",
                "content": "$state:answer_text.result.answer",
            },
        },
        "purpose": "Write the final answer text to /work/answer.txt.",
    })

    expected_authored = list(TOOLS_TO_REGISTER[name])
    expected_reused = sorted(
        t for t in (used_batch_tools | {AGGREGATE_TOOL_NAME}) if t not in expected_authored
    )

    return {
        "task": name,
        "summary": cfg["summary"],
        "gold_op": cfg["gold_op"],
        "expected_authored_tools": expected_authored,
        "expected_reused_tools": expected_reused,
        "n_steps": len(steps),
        "steps": steps,
    }


def write_oracle(oracle_dir: Path, oracle: dict) -> None:
    """Write `<episode>/oracle/oracle.json`."""
    if oracle_dir.exists():
        shutil.rmtree(oracle_dir)
    oracle_dir.mkdir(parents=True)
    (oracle_dir / "oracle.json").write_text(
        json.dumps(oracle, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# ----------------------------------------------------------------------------
# Test fixture — expected answer used by validation tests
# ----------------------------------------------------------------------------


def write_test_fixture(name: str, gold: float) -> None:
    """Write `tests/fixtures/<episode>.json` with the expected answer.

    The fixture lives in the test tree, NOT in gold/, so the only thing
    in gold/ is the oracle. The validation test reads this fixture to
    verify that the hidden test and verifier accept the expected answer.
    """
    TEST_FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    fixture_path = TEST_FIXTURES_DIR / f"{name}.json"
    fixture_path.write_text(
        json.dumps({"gold": gold}, indent=2) + "\n",
        encoding="utf-8",
    )


# ----------------------------------------------------------------------------
# Episode driver
# ----------------------------------------------------------------------------


def generate_episode(name: str, seed: int) -> dict:
    """Generate one episode end-to-end. Returns a small summary dict."""
    if name not in EPISODE_CONFIGS:
        raise ValueError(f"unknown episode: {name}")
    cfg = EPISODE_CONFIGS[name]
    rng = random.Random(seed)

    records = generate_records(
        rng,
        n=cfg["n"],
        with_negatives=cfg["with_negatives"],
        multi_day=cfg["multi_day"],
    )
    plan = build_assets(
        records,
        formats=cfg["formats"],
        with_dupes=cfg["with_dupes"],
        rng=rng,
    )
    gold = compute_gold(records, cfg["gold_op"])
    episode_dir = EPISODES_DIR / name
    episode_dir.mkdir(parents=True, exist_ok=True)

    # 1. Agent-visible files
    write_assets(plan, episode_dir / "assets")
    write_task_yaml(episode_dir, name, cfg)
    # instruction.md is hand-written; never overwritten by the generator.

    # 2. Verifier-only files
    write_hidden_test(episode_dir / "hidden_tests", gold)

    # 3. Reference solution: oracle/oracle.json
    asset_filenames = sorted(p.name for p in (episode_dir / "assets").iterdir() if p.is_file())
    oracle = build_oracle(name, cfg, asset_filenames=asset_filenames)
    write_oracle(episode_dir / "oracle", oracle)

    # 4. Cleanup any legacy gold/ directory left over from older generators.
    legacy_gold = episode_dir / "gold"
    if legacy_gold.exists():
        shutil.rmtree(legacy_gold)

    # 5. Test fixture (lives outside oracle/, used by validation tests)
    write_test_fixture(name, gold)

    return {
        "episode": name,
        "n_records": len(records),
        "n_user_a_records": sum(1 for r in records if r["user_id"] == TARGET_USER),
        "n_files": len(plan),
        "gold": gold,
    }


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate user_spending episode data.")
    parser.add_argument("--episode", choices=sorted(EPISODE_CONFIGS), default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="Override the per-episode default seed.")
    parser.add_argument("--all", action="store_true",
                        help="Regenerate every episode in EPISODE_CONFIGS.")
    args = parser.parse_args(argv)

    if not args.all and args.episode is None:
        parser.error("specify --episode <name> or --all")

    targets = sorted(EPISODE_CONFIGS) if args.all else [args.episode]
    for i, name in enumerate(targets):
        # Default per-episode seed: episode index + 1000 (so the seeds are
        # distinct and reproducible without colliding with seed=0).
        seed = args.seed if args.seed is not None else 1000 + sorted(EPISODE_CONFIGS).index(name)
        info = generate_episode(name, seed=seed)
        print(
            f"  {info['episode']:<28} files={info['n_files']:>3}  "
            f"records={info['n_records']:>3}  user_A_records={info['n_user_a_records']:>3}  "
            f"gold={info['gold']:>10.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
