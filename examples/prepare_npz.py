"""Pack aligned benchmark JSONL rows and precomputed embeddings for llm_router."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def identifiers(rows: list[dict], path: Path) -> tuple[np.ndarray, np.ndarray]:
    datasets, ids = [], []
    for line_number, row in enumerate(rows, start=1):
        if "dataset" not in row or "index" not in row:
            raise ValueError(f"{path}:{line_number}: expected dataset and index fields")
        dataset = str(row["dataset"])
        datasets.append(dataset)
        ids.append(f"{dataset}:{row['index']}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: dataset/index pairs must be unique")
    return np.asarray(datasets, dtype=str), np.asarray(ids, dtype=str)


def scores_from_rows(rows: list[dict], path: Path, models: list[str]) -> np.ndarray:
    matrix = np.empty((len(rows), len(models)), dtype=np.float32)
    for row_index, row in enumerate(rows):
        records = row.get("records")
        if not isinstance(records, dict) or set(records) != set(models):
            raise ValueError(
                f"{path}:{row_index + 1}: every training row must contain the same "
                "complete model pool. Check for missing outcomes before packing."
            )
        for column, model in enumerate(models):
            try:
                score = float(records[model])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{row_index + 1}: invalid score for {model}") from exc
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(
                    f"{path}:{row_index + 1}: score for {model} must be finite and in [0, 1]"
                )
            matrix[row_index, column] = score
    return matrix


def costs_from_rows(rows: list[dict], path: Path, models: list[str]) -> np.ndarray:
    matrix = np.empty((len(rows), len(models)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        usages = row.get("usages")
        if not isinstance(usages, dict) or set(usages) != set(models):
            raise ValueError(
                f"{path}:{row_index + 1}: every training row must contain costs for "
                "the same complete model pool"
            )
        for column, model in enumerate(models):
            usage = usages[model]
            if not isinstance(usage, dict) or "cost" not in usage:
                raise ValueError(f"{path}:{row_index + 1}: missing cost for {model}")
            try:
                cost = float(usage["cost"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{row_index + 1}: invalid cost for {model}") from exc
            if not np.isfinite(cost) or cost < 0:
                raise ValueError(
                    f"{path}:{row_index + 1}: cost for {model} must be finite and nonnegative"
                )
            matrix[row_index, column] = cost
    return matrix


def load_embeddings(path: Path, expected_rows: int, split_name: str) -> np.ndarray:
    try:
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load {split_name} embeddings from {path}") from exc
    if matrix.ndim != 2 or matrix.shape[0] != expected_rows or matrix.shape[1] == 0:
        raise ValueError(
            f"{split_name} embeddings must have {expected_rows} rows; got shape {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError(f"{split_name} embeddings contain nonfinite values")
    return np.asarray(matrix, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--query-jsonl", type=Path, required=True)
    parser.add_argument("--train-embeddings", type=Path, required=True)
    parser.add_argument("--query-embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-costs", action="store_true")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must end in .npz")

    try:
        train_rows = read_jsonl(args.train_jsonl)
        query_rows = read_jsonl(args.query_jsonl)
        first_records = train_rows[0].get("records")
        if not isinstance(first_records, dict) or not first_records:
            raise ValueError(f"{args.train_jsonl}: the first row needs a nonempty records object")
        models = sorted(first_records)
        train_datasets, train_ids = identifiers(train_rows, args.train_jsonl)
        query_datasets, query_ids = identifiers(query_rows, args.query_jsonl)
        overlap = set(train_ids) & set(query_ids)
        if overlap:
            raise ValueError(f"Training and query splits overlap, for example {sorted(overlap)[:3]}")

        train_x = load_embeddings(args.train_embeddings, len(train_rows), "training")
        query_x = load_embeddings(args.query_embeddings, len(query_rows), "query")
        if train_x.shape[1] != query_x.shape[1]:
            raise ValueError("Training and query embeddings have different dimensions")

        arrays = {
            "train_embeddings": train_x,
            "query_embeddings": query_x,
            "train_scores": scores_from_rows(train_rows, args.train_jsonl, models),
            "models": np.asarray(models, dtype=str),
            "train_datasets": train_datasets,
            "train_ids": train_ids,
            "query_datasets": query_datasets,
            "query_ids": query_ids,
        }
        if args.include_costs:
            arrays["train_costs"] = costs_from_rows(train_rows, args.train_jsonl, models)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(
        f"Saved {args.output}: {len(train_rows)} reference queries, "
        f"{len(query_rows)} queries, {len(models)} models, "
        f"{train_x.shape[1]} embedding dimensions."
    )


if __name__ == "__main__":
    main()
