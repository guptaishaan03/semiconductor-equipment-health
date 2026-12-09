"""Split-integrity helpers for WM-811K.

The lot-disjoint rule is a hard gate for this project (see context/README.md):
wafers from the same lot are near-duplicates, so a lot must never appear in
both train and test. These helpers are pure standard-library Python so they
can be tested without the dataset or any heavy dependency.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Hashable, Iterable, Sequence


def assert_no_lot_overlap(train_lots: Iterable[Hashable],
                          test_lots: Iterable[Hashable]) -> bool:
    """Raise AssertionError if any lot appears in both train and test."""
    overlap = set(train_lots) & set(test_lots)
    if overlap:
        raise AssertionError(
            f"Lot leakage: {len(overlap)} lot(s) in both train and test, "
            f"e.g. {sorted(overlap, key=repr)[:5]}"
        )
    return True


def lot_disjoint_split(item_lots: Sequence[Hashable],
                       test_fraction: float = 0.2,
                       seed: int = 0) -> tuple[list[int], list[int]]:
    """Split item indices into (train_idx, test_idx) by whole lots.

    Every item sharing a lot lands on the same side. Deterministic for a
    given seed. Lots are assigned to test (largest lots last-checked against
    the target fraction) until the test side reaches approximately
    ``test_fraction`` of all items.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")

    by_lot: dict[Hashable, list[int]] = defaultdict(list)
    for idx, lot in enumerate(item_lots):
        by_lot[lot].append(idx)

    lots = list(by_lot)
    random.Random(seed).shuffle(lots)

    target_test = test_fraction * len(item_lots)
    test_idx: list[int] = []
    for lot in lots:
        if len(test_idx) >= target_test:
            break
        test_idx.extend(by_lot[lot])

    test_set = set(test_idx)
    train_idx = [i for i in range(len(item_lots)) if i not in test_set]

    assert_no_lot_overlap(
        [item_lots[i] for i in train_idx],
        [item_lots[i] for i in test_idx],
    )
    return sorted(train_idx), sorted(test_idx)


def random_stratified_split(labels: Sequence[Hashable],
                            test_fraction: float = 0.2,
                            seed: int = 0) -> tuple[list[int], list[int]]:
    """Random split stratified by class — the standard (leaky-across-lots)
    practice in the Batch A papers, kept for side-by-side comparison.

    Pure stdlib: within each class, shuffle indices with the seed and send
    a rounded ``test_fraction`` share (at least 1 per class, if the class
    has more than 1 item) to test. Deterministic for a given seed.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    by_class: dict[Hashable, list[int]] = defaultdict(list)
    for idx, lab in enumerate(labels):
        by_class[lab].append(idx)
    rng = random.Random(seed)
    test_idx: list[int] = []
    for lab in sorted(by_class, key=repr):
        idxs = list(by_class[lab])
        rng.shuffle(idxs)
        n_test = int(round(len(idxs) * test_fraction))
        if len(idxs) > 1:
            n_test = min(max(n_test, 1), len(idxs) - 1)
        else:
            n_test = 0
        test_idx.extend(idxs[:n_test])
    test_set = set(test_idx)
    train_idx = [i for i in range(len(labels)) if i not in test_set]
    return sorted(train_idx), sorted(test_idx)
