import argparse
import ast
import csv
import json
import random
import re
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from data_utils import format_datetime, parse_datetime, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
PROCESSED = ROOT / "datasets" / "processed"
csv.field_size_limit(10**9)


@dataclass(frozen=True)
class SourceSpec:
    key: str
    family: str
    path: Path
    archive_start: str
    train_start: str
    test_start: str
    seed: int


SOURCES = {
    "gitbugs_vscode": SourceSpec(
        "gitbugs_vscode", "gitbugs", RAW / "gitbugs" / "gitbugs-main" / "ms_vscode_bugs",
        "2020-01-01T00:00:00Z", "2020-01-01T00:00:00Z", "2022-01-01T00:00:00Z", 42,
    ),
    "tosem_vscode": SourceSpec(
        "tosem_vscode", "tosem", RAW / "tosem_dbrd" / "TOSEM-DBRD-Dataset" / "vscode",
        "2019-01-01T00:00:00Z", "2019-01-01T00:00:00Z", "2020-01-01T00:00:00Z", 43,
    ),
}


class DisjointSet:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        if left == right:
            return
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def load_tosem(path):
    documents = {}
    edges = []
    with (path / "vscode.json").open(encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            issue_id = str(row["bug_id"])
            documents[issue_id] = {
                "issue_id": issue_id,
                "created_at": row["creation_ts"],
                "title": row.get("short_desc") or "",
                "body": row.get("description") or "",
                "resolution": row.get("bug_status") or "",
            }
            duplicate_ids = row.get("dup_id") or []
            if isinstance(duplicate_ids, str):
                duplicate_ids = [duplicate_ids]
            edges.extend((issue_id, str(canonical)) for canonical in duplicate_ids)
    return documents, edges


def load_gitbugs(path):
    documents = {}
    with zipfile.ZipFile(path / "vscode_bugs.csv.zip") as archive:
        text = archive.read("vscode_bugs.csv").decode("utf-8-sig", errors="replace").replace("\x00", "")
    for row in csv.DictReader(text.splitlines()):
        issue_id = row["Issue id"].strip()
        documents[issue_id] = {
            "issue_id": issue_id,
            "created_at": row["Created"],
            "title": row["Summary"] or "",
            "body": row["Description"] or "",
            "resolution": row["Resolution"] or "",
        }
    edges = []
    with (path / "vscode_bugs-combined.csv").open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            canonical = row["Issue id"].strip()
            edges.extend((str(duplicate), canonical) for duplicate in ast.literal_eval(row["Duplicates"]))
    return documents, edges


def clean_text(value, limit):
    value = re.sub(r"<!--.*?-->", " ", value, flags=re.DOTALL)
    value = value.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    value = "".join(char for char in value if char in "\n\t" or ord(char) >= 32)
    value = "\n".join(line.rstrip() for line in value.split("\n"))
    value = re.sub(r"\n{3,}", "\n\n", value).strip()
    marker = "\n[TRUNCATED]"
    if len(value) > limit:
        value = value[: limit - len(marker)].rstrip() + marker
    return value


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)

    def at(fraction):
        position = (len(values) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        return round(values[lower] + (values[upper] - values[lower]) * (position - lower), 2)

    return {"p25": at(0.25), "p50": at(0.5), "p75": at(0.75), "p90": at(0.9), "p95": at(0.95), "max": values[-1]}


def load_source(spec):
    if spec.family == "tosem":
        return load_tosem(spec.path)
    return load_gitbugs(spec.path)


def query_record(document, canonical_id=None, group_id=None):
    return {
        "issue_id": document["issue_id"],
        "created_at": document["created_at"],
        "title": document["title"],
        "body": document["body"],
        "is_duplicate": canonical_id is not None,
        "canonical_id": canonical_id,
        "group_id": group_id,
    }


def choose(records, count, seed):
    if len(records) < count:
        raise ValueError(f"Need {count} examples, got {len(records)}")
    selected = random.Random(seed).sample(records, count)
    return sorted(selected, key=lambda record: (record["created_at"], record["issue_id"]))


def combine_and_shuffle(positives, negatives, seed):
    combined = positives + negatives
    random.Random(seed).shuffle(combined)
    return combined


def process_source(spec):
    raw_documents, edges = load_source(spec)
    dsu = DisjointSet()
    for left, right in edges:
        dsu.union(left, right)

    documents = {}
    for issue_id, raw in raw_documents.items():
        title = clean_text(raw["title"], 500)
        body = clean_text(raw["body"], 2000)
        if not title or not body:
            continue
        documents[issue_id] = {
            **raw,
            "created_at": format_datetime(parse_datetime(raw["created_at"])),
            "title": title,
            "body": body,
            "resolution": raw["resolution"],
        }

    timestamps = sorted(parse_datetime(document["created_at"]) for document in documents.values())
    archive_start = parse_datetime(spec.archive_start)
    train_start = parse_datetime(spec.train_start)
    test_start = parse_datetime(spec.test_start)

    def has_history(issue_id):
        created_at = parse_datetime(documents[issue_id]["created_at"])
        return bisect_left(timestamps, created_at) >= 10

    groups = defaultdict(list)
    for issue_id in documents:
        if issue_id in dsu.parent:
            groups[dsu.find(issue_id)].append(issue_id)

    positives = []
    group_sizes = []
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda issue_id: (documents[issue_id]["created_at"], issue_id))
        canonical_id = members[0]
        group_id = min(members)
        group_sizes.append(len(members))
        for issue_id in members[1:]:
            created_at = parse_datetime(documents[issue_id]["created_at"])
            if created_at < train_start or documents[canonical_id]["created_at"] >= documents[issue_id]["created_at"] or not has_history(issue_id):
                continue
            positives.append({
                **query_record(documents[issue_id], canonical_id, group_id),
                "period": "test" if parse_datetime(documents[issue_id]["created_at"]) >= test_start else "train",
            })

    related = set(dsu.parent)
    negatives = []
    for issue_id, document in documents.items():
        created_at = parse_datetime(document["created_at"])
        if created_at < train_start or issue_id in related or not has_history(issue_id):
            continue
        if spec.family == "gitbugs" and document["resolution"] not in {"completed", "not_planned"}:
            continue
        negatives.append({
            **query_record(document),
            "period": "test" if created_at >= test_start else "train",
        })

    result_splits = {}
    for period, seed_offset in (("train", 0), ("test", 100)):
        period_positives = [record for record in positives if record["period"] == period]
        period_negatives = [record for record in negatives if record["period"] == period]
        selected_positives = choose(period_positives, 200, spec.seed + seed_offset)
        selected_negatives = choose(period_negatives, 200, spec.seed + seed_offset + 1)
        if period == "test":
            result_splits["test"] = combine_and_shuffle(selected_positives, selected_negatives, spec.seed + 102)
        else:
            result_splits["train"] = combine_and_shuffle(selected_positives[:100], selected_negatives[:100], spec.seed + 3)
            result_splits["val"] = combine_and_shuffle(selected_positives[100:], selected_negatives[100:], spec.seed + 4)

    output = PROCESSED / spec.key
    ordered_documents = sorted(documents.values(), key=lambda document: (document["created_at"], document["issue_id"]))
    write_jsonl(output / "documents.jsonl", ordered_documents)
    write_jsonl(output / "archive.jsonl", [document for document in ordered_documents if parse_datetime(document["created_at"]) < archive_start])
    for split, records in result_splits.items():
        write_jsonl(output / f"{split}.jsonl", records)

    raw_body_lengths = [len(document["body"]) for document in raw_documents.values()]
    cleaned_body_lengths = [len(document["body"]) for document in documents.values()]
    stats = {
        "source": spec.key,
        "periods": {
            "archive_before": spec.archive_start,
            "train_val_from": spec.train_start,
            "test_from": spec.test_start,
        },
        "raw": {
            "documents": len(raw_documents),
            "duplicate_edges": len(edges),
            "missing_title": sum(not document["title"].strip() for document in raw_documents.values()),
            "missing_body": sum(not document["body"].strip() for document in raw_documents.values()),
            "body_length": quantiles(raw_body_lengths),
            "issues_per_year": dict(sorted(Counter(document["created_at"][:4] for document in raw_documents.values()).items())),
        },
        "cleaned": {
            "documents": len(documents),
            "dropped": len(raw_documents) - len(documents),
            "truncated_bodies": sum(document["body"].endswith("[TRUNCATED]") for document in documents.values()),
            "body_length": quantiles(cleaned_body_lengths),
            "issues_per_year": dict(sorted(Counter(document["created_at"][:4] for document in documents.values()).items())),
            "archive_documents": sum(parse_datetime(document["created_at"]) < archive_start for document in documents.values()),
            "duplicate_groups": len(group_sizes),
            "largest_groups": sorted(group_sizes, reverse=True)[:10],
            "eligible_positives": {
                "train_val": sum(record["period"] == "train" for record in positives),
                "test": sum(record["period"] == "test" for record in positives),
            },
            "eligible_negatives": {
                "train_val": sum(record["period"] == "train" for record in negatives),
                "test": sum(record["period"] == "test" for record in negatives),
            },
        },
        "splits": {
            split: {
                "total": len(records),
                "positives": sum(record["is_duplicate"] for record in records),
                "negatives": sum(not record["is_duplicate"] for record in records),
                "first": min(record["created_at"] for record in records),
                "last": max(record["created_at"] for record in records),
            }
            for split, records in result_splits.items()
        },
    }
    stats["splits"]["archive"] = {"total": stats["cleaned"]["archive_documents"]}
    write_json(output / "stats.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    args = parser.parse_args()
    for key in args.sources:
        stats = process_source(SOURCES[key])
        print(key, json.dumps({"cleaned": stats["cleaned"]["documents"], "splits": stats["splits"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
