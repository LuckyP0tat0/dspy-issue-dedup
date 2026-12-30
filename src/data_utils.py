import json
import re
from datetime import datetime, timezone
from pathlib import Path


def parse_datetime(value):
    value = re.sub(r"\s+([+-]\d{2}:?\d{2})$", r"\1", value.strip())
    value = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", value)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def format_datetime(value):
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def read_jsonl(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
