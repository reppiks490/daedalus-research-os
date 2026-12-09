from pathlib import Path
import pandas as pd
from daedalus.catalog import build_catalog, profile_csv


def test_exact_duplicates_are_marked_but_distinct_mechanics_preserved(tmp_path: Path):
    a = pd.DataFrame({"time":[1,2,3],"open":[1,1,1],"high":[2,2,2],"low":[0,0,0],"close":[1,1,1]})
    b = pd.DataFrame({"time":[1,1.001,2],"open":[1,1,1],"high":[2,2,2],"low":[0,0,0],"close":[1,1,1]})
    a.to_csv(tmp_path/"X, 1.csv",index=False)
    a.to_csv(tmp_path/"X, 1 2.csv",index=False)
    b.to_csv(tmp_path/"X, 1 3.csv",index=False)
    cat = build_catalog(tmp_path)
    assert len(cat)==3
    assert cat.sha256.nunique()==2
    assert cat.mechanics_signature.nunique()==2


def test_multiple_roots_preserve_distinct_files_without_double_scanning_overlap(tmp_path: Path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    frame = pd.DataFrame({"time": [1, 2], "open": [1, 1], "high": [2, 2],
                          "low": [0, 0], "close": [1, 1]})
    frame.to_csv(a / "NQ, 20.csv", index=False)
    frame.to_csv(b / "NQ, 20.csv", index=False)
    cat = build_catalog([a, b, a])
    assert len(cat) == 2
    assert cat.sha256.nunique() == 1
    assert set(cat.exact_duplicate_count) == {2}
    assert len(set(cat.path)) == 2


def test_catalog_rejects_missing_root(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError, match="not a directory"):
        build_catalog([tmp_path / "missing"])


def test_unreadable_prices_are_unmeasured_not_flat(tmp_path: Path):
    path = tmp_path / "unreadable.csv"
    pd.DataFrame({"time": [1, 2, 3], **{
        key: ["bad"] * 3 for key in ("open", "high", "low", "close")
    }}).to_csv(path, index=False)
    profile = profile_csv(path)
    assert profile.zero_range_ratio is None
    assert profile.median_true_range_bps is None
    assert profile.ohlc_sample_rows_measured == 0
    assert profile.ohlc_sample_rows_unmeasured == 3
    assert not profile.ohlc_sample_is_complete


def test_price_metrics_use_only_complete_finite_ohlc_rows(tmp_path: Path):
    path = tmp_path / "mixed.csv"
    pd.DataFrame({
        "time": [1, 2, 3, 4, 5, 6],
        "open": [10, 10, "bad", 10, 10, 10],
        "high": [10, 12, 10, float("inf"), 10, 10],
        "low": [10, 8, 10, 10, float("nan"), 10],
        "close": [10, 10, 10, 10, 10, "bad"],
    }).to_csv(path, index=False)
    profile = profile_csv(path)
    assert profile.zero_range_ratio == 0.5
    assert profile.median_true_range_bps == 2000.0
    assert profile.ohlc_sample_rows_measured == 2
    assert profile.ohlc_sample_rows_unmeasured == 4
    assert not profile.ohlc_sample_is_complete


def test_missing_or_empty_price_columns_remain_unmeasured(tmp_path: Path):
    missing = tmp_path / "missing.csv"
    pd.DataFrame({"time": [1, 2], "close": [10, 10]}).to_csv(missing, index=False)
    empty = tmp_path / "empty.csv"
    pd.DataFrame(columns=["time", "open", "high", "low", "close"]).to_csv(empty, index=False)
    for path, count in ((missing, 2), (empty, 0)):
        profile = profile_csv(path)
        assert profile.zero_range_ratio is None
        assert profile.ohlc_sample_rows_measured == 0
        assert profile.ohlc_sample_rows_unmeasured == count
        assert not profile.ohlc_sample_is_complete


def test_real_flat_prices_preserve_measured_zero_range(tmp_path: Path):
    path = tmp_path / "flat.csv"
    pd.DataFrame({"time": [1, 2], **{
        key: [10, 10] for key in ("open", "high", "low", "close")
    }}).to_csv(path, index=False)
    profile = profile_csv(path)
    assert profile.zero_range_ratio == 1.0
    assert profile.median_true_range_bps == 0.0
    assert profile.ohlc_sample_rows_measured == 2
    assert profile.ohlc_sample_rows_unmeasured == 0
    assert profile.ohlc_sample_is_complete
    # This fixture's observed signature before missing-measurement repair.
    assert profile.mechanics_signature == "1707617237ceb9a58e9d"
