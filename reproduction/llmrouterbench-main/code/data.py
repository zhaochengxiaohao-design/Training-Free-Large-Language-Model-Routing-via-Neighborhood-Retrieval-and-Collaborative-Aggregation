"""Portable frozen arrays and split indices; never downloads or re-encodes data."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from protocol import SEEDS, SETTING, normalize_view


@dataclass
class Split:
    x: np.ndarray
    y: np.ndarray
    c: np.ndarray
    present: np.ndarray
    datasets: np.ndarray
    ids: np.ndarray
    x_avengers: np.ndarray
    y_reference: np.ndarray


@dataclass
class BenchmarkData:
    train: Split
    test: Split
    models: np.ndarray
    metadata: dict
    train_index: np.ndarray
    test_index: np.ndarray
    layout: str


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(value).tobytes(order="C")).hexdigest()


def text_array(value, name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim != 1 or value.dtype.kind not in "US":
        raise ValueError(f"{name} must be a one-dimensional Unicode/bytes array, not pickle")
    result = value.astype(str)
    if any(not text.strip() for text in result):
        raise ValueError(f"{name} has empty names")
    return result


def _indices(value, n: int, name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim != 1 or value.dtype.kind not in "iu" or len(value) == 0:
        raise ValueError(f"{name} must be a nonempty integer vector")
    value = value.astype(np.int64)
    if np.any(value < 0) or np.any(value >= n) or len(np.unique(value)) != len(value):
        raise ValueError(f"{name} contains duplicate/out-of-range indices")
    return value


def _split(arrays, suffix: str, index: np.ndarray | None, need_separate_view: bool) -> Split:
    def take(name, default=None):
        key = name + suffix
        if key in arrays:
            value = np.asarray(arrays[key])
        elif default is not None:
            return default
        else:
            raise ValueError(f"Missing required input array {key}")
        return value if index is None else value[index]
    x = np.asarray(take("X"), dtype=np.float32)
    # Keep original score precision for the v5 Query/Item-CF comparator.
    y_reference = np.asarray(take("Y_reference", take("Y")), dtype=np.float64)
    y = np.asarray(take("Y"), dtype=np.float32)
    x_avengers = take("X_avengers", None if need_separate_view else x)
    return Split(x=x, y=y, y_reference=y_reference,
                 c=np.asarray(take("C"), dtype=np.float64),
                 present=np.asarray(take("present"), dtype=bool),
                 datasets=text_array(take("datasets"), "datasets"),
                 ids=text_array(take("ids"), "ids"),
                 x_avengers=np.asarray(x_avengers, dtype=np.float32))


def _validate_split(split: Split, model_count: int, name: str, benchmark: str):
    n = len(split.y)
    if n < 1 or split.y.shape != (n, model_count):
        raise ValueError(f"{name}: label/model axis mismatch")
    for key in ("y_reference", "c", "present"):
        if getattr(split, key).shape != split.y.shape:
            raise ValueError(f"{name}: {key} axis mismatch")
    for key in ("x", "x_avengers"):
        value = getattr(split, key)
        if value.ndim != 2 or value.shape[0] != n or value.shape[1] < 1:
            raise ValueError(f"{name}: {key} query axis mismatch")
        if not np.isfinite(value).all():
            raise ValueError(f"{name}: {key} contains nonfinite features")
    if len(split.datasets) != n or len(split.ids) != n:
        raise ValueError(f"{name}: query metadata axis mismatch")
    if not split.present.all():
        raise ValueError("This formal entry point requires fully observed model pools")
    for key in ("y", "y_reference", "c"):
        if not np.isfinite(getattr(split, key)).all():
            raise ValueError(f"{name}: {key} contains nonfinite observed values")
    if np.any(split.y_reference < 0) or np.any(split.y_reference > 1) or np.any(split.c < 0):
        raise ValueError(f"{name}: scores must be in [0,1], costs nonnegative")
    if benchmark == "routerbench" and split.x.shape[1] != 384:
        raise ValueError("RouterBench must use the frozen native 384-dimensional embeddings")
    identities = list(zip(split.datasets.tolist(), split.ids.tolist()))
    if len(set(identities)) != len(identities):
        raise ValueError(f"{name}: duplicate (dataset,query ID) identities")


def load_benchmark(path: Path, benchmark: str, seed: int) -> BenchmarkData:
    if benchmark not in SETTING or seed not in SEEDS:
        raise ValueError("Benchmark and seed must be from the frozen official protocol")
    with np.load(path, allow_pickle=False) as arrays:
        if "metadata_json" not in arrays:
            raise ValueError("Missing metadata_json; encoding views cannot be inferred safely")
        serialized = np.asarray(arrays["metadata_json"]).item()
        if isinstance(serialized, bytes):
            serialized = serialized.decode("utf-8")
        metadata = json.loads(str(serialized))
        if not isinstance(metadata, dict):
            raise ValueError("metadata_json must contain a JSON object")
        if metadata.get("benchmark") != benchmark:
            raise ValueError("Requested benchmark differs from metadata_json")
        for key in ("view", "avengers_view"):
            if normalize_view(metadata.get(key, "")) != SETTING[benchmark][key]:
                raise ValueError(f"Frozen {key} mismatch: {metadata.get(key)!r}")
        models = text_array(arrays["models"], "models")
        if len(np.unique(models)) != len(models):
            raise ValueError("Model names must be unique")
        if benchmark == "routerbench" and models.tolist() == [str(i) for i in range(len(models))]:
            raise ValueError("RouterBench requires real model names, not numeric placeholders")
        separate = SETTING[benchmark]["view"] != SETTING[benchmark]["avengers_view"]
        if "X" in arrays:
            layout = "global_arrays_frozen_split_indices"
            n = len(arrays["Y"])
            tr = _indices(arrays[f"split_train_{seed}"], n, "train indices")
            te = _indices(arrays[f"split_test_{seed}"], n, "test indices")
            if np.intersect1d(tr, te).size:
                raise ValueError("Training and test row indices overlap")
            train = _split(arrays, "", tr, separate)
            test = _split(arrays, "", te, separate)
        else:
            layout = "one_seed_arrays"
            if int(metadata.get("seed", -1)) != seed:
                raise ValueError("Per-seed input metadata seed mismatch")
            train = _split(arrays, "_train", None, separate)
            test = _split(arrays, "_test", None, separate)
            tr = np.arange(len(train.y), dtype=np.int64)
            te = np.arange(len(test.y), dtype=np.int64)
    _validate_split(train, len(models), "train", benchmark)
    _validate_split(test, len(models), "test", benchmark)
    if train.x.shape[1] != test.x.shape[1] or train.x_avengers.shape[1] != test.x_avengers.shape[1]:
        raise ValueError("Training and test embedding dimensions differ")
    if set(zip(train.datasets, train.ids)) & set(zip(test.datasets, test.ids)):
        raise ValueError("Training and test (dataset,query ID) identities overlap")
    if not np.array_equal(train.y, train.y_reference.astype(np.float32)) or not np.array_equal(
        test.y, test.y_reference.astype(np.float32)
    ):
        raise ValueError("Y and Y_reference represent different labels, rather than only precision")
    return BenchmarkData(train, test, models, metadata, tr, te, layout)
