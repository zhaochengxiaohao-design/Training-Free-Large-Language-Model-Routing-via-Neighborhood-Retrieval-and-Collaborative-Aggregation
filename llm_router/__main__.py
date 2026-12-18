"""Run the router on a NumPy archive containing embeddings and model outcomes."""

import argparse
from pathlib import Path

import numpy as np

from . import route
from .protocol import SETTING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input .npz archive")
    parser.add_argument("--output", type=Path, required=True, help="New output .npz file")
    parser.add_argument("--benchmark", choices=tuple(SETTING), default="performance")
    parser.add_argument("--alpha", type=float, help="Accuracy weight for cost-aware routing")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    try:
        with np.load(args.input, allow_pickle=False) as data:
            result = route(
                data["train_embeddings"],
                data["query_embeddings"],
                data["train_scores"],
                data["train_costs"] if "train_costs" in data else None,
                benchmark=args.benchmark,
                alpha=args.alpha,
            )
        arrays = {
            "model_indices": result.model_indices,
            "predicted_accuracy": result.predicted_accuracy,
        }
        if result.predicted_cost is not None:
            arrays["predicted_cost"] = result.predicted_cost
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
