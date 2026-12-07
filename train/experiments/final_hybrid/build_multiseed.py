"""Build frozen F15 seed ensembles and their 0/1/2 prediction mean."""
from __future__ import annotations

import argparse

from train.experiments.final_hybrid.assemble_proxy import assemble_fold, assemble_multiseed_fold


def build(folds: list[str]) -> list[dict]:
    results = []
    for fold in folds:
        # Seed 0 is the already generated, provenance-verified Phase 9.1 artifact.
        for seed in (1, 2):
            assemble_fold(fold, seed=seed)
        results.append(assemble_multiseed_fold(fold))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", default="F1,F2,F3")
    args = parser.parse_args()
    build([x for x in args.folds.split(",") if x])


if __name__ == "__main__":
    main()
