"""Catalog mechanics must not present head-sample behaviour as file-wide fact.

`profile_csv` reads at most `sample_rows` rows, so every cadence, duplicate and
monotonicity metric it records describes the head of the file. For a longer
file those metrics were still published as the file's mechanics class, which
makes a reversed or duplicated tail invisible to the catalog.
"""

from pathlib import Path

import pandas as pd

from daedalus.catalog import build_catalog, profile_csv


def _frame(times):
    return pd.DataFrame({
        "time": times,
        "open": [1.0] * len(times),
        "high": [2.0] * len(times),
        "low": [0.0] * len(times),
        "close": [1.0] * len(times),
    })


def test_reversed_tail_is_not_reported_as_whole_file_fixed_cadence(tmp_path: Path):
    # Regular 60s head, then a descending tail that only exists past the sample.
    head = list(range(0, 60 * 50_000, 60))
    tail = list(range(60 * 50_000, 60 * 40_000, -60))
    path = tmp_path / "NQ, 20m.csv"
    _frame(head + tail).to_csv(path, index=False)

    profile = profile_csv(path)

    assert profile.rows == len(head) + len(tail)
    assert profile.rows_sampled == 50_000
    assert profile.mechanics_is_partial_scan is True
    assert profile.mechanics_class == "partial_scan_unresolved", profile.mechanics_class


def test_short_file_still_gets_a_whole_file_mechanics_class(tmp_path: Path):
    path = tmp_path / "NQ, 20m.csv"
    _frame(list(range(0, 60 * 100, 60))).to_csv(path, index=False)

    profile = profile_csv(path)

    assert profile.mechanics_is_partial_scan is False
    assert profile.mechanics_class == "fixed_cadence_like", profile.mechanics_class


def test_catalog_surfaces_the_partial_scan_flag(tmp_path: Path):
    head = list(range(0, 60 * 50_000, 60))
    tail = list(range(60 * 50_000, 60 * 40_000, -60))
    _frame(head + tail).to_csv(tmp_path / "NQ, 20m.csv", index=False)

    catalog = build_catalog(tmp_path)

    assert len(catalog) == 1
    assert bool(catalog.loc[0, "mechanics_is_partial_scan"]) is True
