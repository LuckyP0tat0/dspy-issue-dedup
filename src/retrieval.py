import argparse
import json
import math
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from pathlib import Path

from data_utils import parse_datetime, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "datasets" / "processed"


def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def document_text(document):
    return f"{document['title']} {document['title']} {document['body']}"


class Retriever(ABC):
    @abstractmethod
    def fit(self, documents, reference_documents):
        pass

    @abstractmethod
    def search(self, text, top_k=10, before=None, exclude_id=None):
        pass


class BM25Retriever(Retriever):
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b

    def fit(self, documents, reference_documents):
        self.documents = documents
        self.document_ids = [document["issue_id"] for document in documents]
        self.created_at = [parse_datetime(document["created_at"]) for document in documents]
        self.postings = defaultdict(list)
        self.document_lengths = []
        reference_ids = {document["issue_id"] for document in reference_documents}
        document_frequency = Counter()
        reference_lengths = []

        for index, document in enumerate(documents):
            tokens = tokenize(document_text(document))
            self.document_lengths.append(len(tokens))
            if document["issue_id"] in reference_ids:
                reference_lengths.append(len(tokens))
                document_frequency.update(set(tokens))
            for term, frequency in Counter(tokens).items():
                self.postings[term].append((index, frequency))

        if not reference_documents:
            raise ValueError("Reference archive is empty")
        self.reference_size = len(reference_documents)
        self.average_length = sum(reference_lengths) / len(reference_lengths)
        self.idf = {
            term: math.log(1 + (self.reference_size - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self.default_idf = math.log(1 + (self.reference_size + 0.5) / 0.5)
        return self

    def search(self, text, top_k=10, before=None, exclude_id=None):
        scores = defaultdict(float)
        for term in set(tokenize(text)):
            inverse_frequency = self.idf.get(term, self.default_idf)
            for index, frequency in self.postings.get(term, []):
                issue_id = self.document_ids[index]
                if issue_id == exclude_id or (before is not None and self.created_at[index] >= before):
                    continue
                length = self.document_lengths[index]
                normalization = frequency + self.k1 * (1 - self.b + self.b * length / self.average_length)
                scores[index] += inverse_frequency * frequency * (self.k1 + 1) / normalization

        ranked = sorted(scores, key=lambda index: (-scores[index], self.document_ids[index]))[:top_k]
        return [
            {"issue_id": self.document_ids[index], "score": round(scores[index], 6)}
            for index in ranked
        ]


RETRIEVER_REGISTRY = {}


def register_retriever(name, factory):
    RETRIEVER_REGISTRY[name] = factory


def create_retriever(name):
    if name not in RETRIEVER_REGISTRY:
        raise ValueError(f"Unknown retriever: {name}. Available: {sorted(RETRIEVER_REGISTRY)}")
    return RETRIEVER_REGISTRY[name]()


register_retriever("bm25", BM25Retriever)


def enrich_candidates(query, candidates, documents):
    top_score = candidates[0]["score"] if candidates and candidates[0]["score"] > 0 else 1.0
    return [
        {
            "issue_id": candidate["issue_id"],
            "created_at": documents[candidate["issue_id"]]["created_at"],
            "title": documents[candidate["issue_id"]]["title"],
            "body": documents[candidate["issue_id"]]["body"],
            "score": candidate["score"],
            "normalized_score": round(candidate["score"] / top_score, 6),
        }
        for candidate in candidates
    ]


def baseline_prediction(candidates, threshold):
    return [candidate["issue_id"] for candidate in candidates if candidate["score"] >= threshold][:3]


def retrieval_metrics(records):
    positives = [record for record in records if record["is_duplicate"]]
    reciprocal_ranks = []
    for record in positives:
        ids = [candidate["issue_id"] for candidate in record["candidates"]]
        rank = ids.index(record["canonical_id"]) + 1 if record["canonical_id"] in ids else None
        reciprocal_ranks.append(1 / rank if rank else 0)
    return {
        "count": len(positives),
        "recall_at_10": sum(rank > 0 for rank in reciprocal_ranks) / len(reciprocal_ranks),
        "mrr_at_10": sum(reciprocal_ranks) / len(reciprocal_ranks),
    }


def baseline_metrics(records, threshold):
    positives = [record for record in records if record["is_duplicate"]]
    negatives = [record for record in records if not record["is_duplicate"]]
    hits = []
    reciprocal_ranks = []
    for record in positives:
        prediction = baseline_prediction(record["candidates"], threshold)
        rank = prediction.index(record["canonical_id"]) + 1 if record["canonical_id"] in prediction else None
        hits.append(bool(rank))
        reciprocal_ranks.append(1 / rank if rank else 0)
    abstentions = [not baseline_prediction(record["candidates"], threshold) for record in negatives]
    hit_at_3 = sum(hits) / len(hits)
    abstention = sum(abstentions) / len(abstentions)
    return {
        "hit_at_3": hit_at_3,
        "mrr_at_3": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "abstention_accuracy": abstention,
        "false_positive_rate": 1 - abstention,
        "objective": 0.6 * hit_at_3 + 0.4 * abstention,
    }


def choose_threshold(records):
    scores = sorted({candidate["score"] for record in records for candidate in record["candidates"]})
    if not scores:
        scores = [0.0]
    thresholds = sorted({0.0, *(scores[round((len(scores) - 1) * step / 100)] for step in range(101)), scores[-1] + 1e-6})
    curve = []
    for threshold in thresholds:
        metrics = baseline_metrics(records, threshold)
        curve.append({"threshold": threshold, **metrics})
    best = max(curve, key=lambda row: (row["objective"], row["abstention_accuracy"], row["threshold"]))
    return best["threshold"], curve


def run_source(source, retriever_name, reuse_candidates=False):
    root = PROCESSED / source
    documents_list = read_jsonl(root / "documents.jsonl")
    documents = {document["issue_id"]: document for document in documents_list}

    if not reuse_candidates:
        archive = read_jsonl(root / "archive.jsonl")
        retriever = create_retriever(retriever_name).fit(documents_list, archive)

    splits = {}
    for split in ("train", "val", "test"):
        input_path = root / (f"{split}_cand.jsonl" if reuse_candidates else f"{split}.jsonl")
        records = read_jsonl(input_path)
        if not reuse_candidates:
            for index, record in enumerate(records, 1):
                candidates = retriever.search(
                    document_text(record),
                    top_k=10,
                    before=parse_datetime(record["created_at"]),
                    exclude_id=record["issue_id"],
                )
                record["candidates"] = enrich_candidates(record, candidates, documents)
                if index % 100 == 0:
                    print(source, split, index, "/", len(records), flush=True)
        splits[split] = records

    threshold, curve = choose_threshold(splits["val"])
    metrics = {
        "source": source,
        "retriever": retriever_name,
        "top_k": 10,
        "retrieval": {split: retrieval_metrics(records) for split, records in splits.items()},
        "baseline": {
            "rule": "up to 3 candidates with BM25 score >= threshold",
            "threshold": threshold,
            "train": baseline_metrics(splits["train"], threshold),
            "val": baseline_metrics(splits["val"], threshold),
            "test": baseline_metrics(splits["test"], threshold),
            "always_top3": {split: baseline_metrics(records, 0.0) for split, records in splits.items()},
            "threshold_curve": curve,
        },
    }

    for split, records in splits.items():
        for record in records:
            record["baseline_prediction"] = baseline_prediction(record["candidates"], threshold)
        write_jsonl(root / f"{split}_cand.jsonl", records)

    errors = []
    for record in splits["test"]:
        if not record["is_duplicate"]:
            continue
        candidate_ids = [candidate["issue_id"] for candidate in record["candidates"]]
        if record["canonical_id"] not in candidate_ids:
            error_type = "retrieval_miss"
        elif record["canonical_id"] not in record["baseline_prediction"]:
            error_type = "threshold_miss"
        else:
            continue
        errors.append({
            "issue_id": record["issue_id"],
            "canonical_id": record["canonical_id"],
            "title": record["title"],
            "error_type": error_type,
            "baseline_prediction": record["baseline_prediction"],
            "candidates": [{"issue_id": candidate["issue_id"], "title": candidate["title"], "normalized_score": candidate["normalized_score"]} for candidate in record["candidates"]],
        })
    write_jsonl(root / "test_errors.jsonl", errors)
    write_json(root / "metrics.json", metrics)
    print(json.dumps({"source": source, "retrieval_test": metrics["retrieval"]["test"], "baseline_test": metrics["baseline"]["test"]}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=["gitbugs_vscode", "tosem_vscode"])
    parser.add_argument("--retriever", default="bm25", choices=sorted(RETRIEVER_REGISTRY))
    parser.add_argument("--reuse-candidates", action="store_true")
    args = parser.parse_args()
    for source in args.sources:
        run_source(source, args.retriever, args.reuse_candidates)


if __name__ == "__main__":
    main()
