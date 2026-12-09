from __future__ import annotations

import csv
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .utils import sha256_file, stable_hash


@dataclass(frozen=True)
class SourceProfile:
    path: str
    filename: str
    symbol_hint: str
    suffix_hint: str
    rows: int
    columns: tuple[str, ...]
    has_volume: bool
    sha256: str
    exact_duplicate_group: str
    first_time: float | None
    last_time: float | None
    median_delta_seconds: float | None
    p05_delta_seconds: float | None
    p95_delta_seconds: float | None
    regularity_ratio: float
    duplicate_timestamp_ratio: float
    backward_timestamp_ratio: float
    fractional_timestamp_ratio: float
    zero_range_ratio: float | None
    ohlc_sample_rows_measured: int
    ohlc_sample_rows_unmeasured: int
    ohlc_sample_is_complete: bool
    median_true_range_bps: float | None
    volume_non_null_ratio: float | None
    mechanics_class: str
    mechanics_signature: str
    rows_sampled: int
    mechanics_is_partial_scan: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_name(path: Path) -> tuple[str, str]:
    stem = path.stem
    if "," in stem:
        symbol, suffix = stem.split(",", 1)
        return symbol.strip(), suffix.strip()
    return stem, ""


def discover_csvs(root: Path | Iterable[Path]) -> list[Path]:
    roots = [root] if isinstance(root, Path) else list(root)
    out: list[Path] = []
    seen_paths: set[Path] = set()
    for source_root in roots:
        source_root = source_root.expanduser().resolve()
        if not source_root.is_dir():
            raise ValueError(f"CSV root is not a directory: {source_root}")
        for path in source_root.rglob("*.csv"):
            name = path.name
            if name.startswith("._") or "__MACOSX" in path.parts:
                continue
            if path.is_file() and path not in seen_paths:
                out.append(path)
                seen_paths.add(path)
    return sorted(out)


def _count_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        return max(sum(1 for _ in f) - 1, 0)


def profile_csv(path: Path, sample_rows: int = 50_000) -> SourceProfile:
    symbol, suffix = _parse_name(path)
    digest = sha256_file(path)
    try:
        # Metrics below are computed from at most `sample_rows`.
        df = pd.read_csv(path, nrows=sample_rows)
    except Exception as exc:
        raise ValueError(f"Unable to parse CSV {path}: {exc}") from exc
    cols = tuple(str(c) for c in df.columns)
    lower = {str(c).lower(): c for c in df.columns}
    has_volume = "volume" in lower
    rows = _count_rows(path)

    time_col = lower.get("time")
    if time_col is None or df.empty:
        first = last = med = p05 = p95 = None
        reg = dup = backward = frac = 0.0
    else:
        t = pd.to_numeric(df[time_col], errors="coerce").dropna().to_numpy(dtype=float)
        first = float(t[0]) if len(t) else None
        last = float(t[-1]) if len(t) else None
        frac = float(np.mean(np.abs(t - np.round(t)) > 1e-9)) if len(t) else 0.0
        dup = float(1.0 - len(np.unique(t)) / len(t)) if len(t) else 0.0
        d_all = np.diff(t)
        finite_d = d_all[np.isfinite(d_all)]
        backward = float(np.mean(finite_d < 0)) if len(finite_d) else 0.0
        d = finite_d[finite_d >= 0]
        positive = d[d > 0]
        if len(positive):
            med = float(np.median(positive))
            p05 = float(np.quantile(positive, 0.05))
            p95 = float(np.quantile(positive, 0.95))
            tol = max(1e-9, abs(med) * 0.01)
            reg = float(np.mean(np.abs(positive - med) <= tol))
        else:
            med = p05 = p95 = None
            reg = 0.0

    ohlc = {k: lower.get(k) for k in ("open", "high", "low", "close")}
    measured_rows = 0
    if all(ohlc.values()) and not df.empty:
        prices = pd.DataFrame({
            key: pd.to_numeric(df[column], errors="coerce")
            for key, column in ohlc.items()
        })
        with np.errstate(over="ignore", invalid="ignore"):
            rng = (prices["high"] - prices["low"]).abs()
        # The ratio describes measurable OHLC rows in this sample. Missing or
        # nonfinite prices are counted explicitly, never converted to flat bars.
        measured = np.isfinite(prices).all(axis=1) & np.isfinite(rng)
        measured_rows = int(measured.sum())
        zero_range = float((rng[measured] == 0).mean()) if measured_rows else None
        base = prices.loc[measured, "close"].abs().replace(0, np.nan)
        tr_bps = (rng[measured] / base * 10_000).replace([np.inf, -np.inf], np.nan).dropna()
        med_tr = float(tr_bps.median()) if len(tr_bps) else None
    else:
        zero_range = None
        med_tr = None
    unmeasured_rows = int(len(df)) - measured_rows
    ohlc_complete = bool(measured_rows) and unmeasured_rows == 0

    if has_volume:
        v = pd.to_numeric(df[lower["volume"]], errors="coerce")
        vol_ratio = float(v.notna().mean()) if len(v) else 0.0
    else:
        vol_ratio = None

    mechanics = {
        "median_delta_seconds": med,
        "p05_delta_seconds": p05,
        "p95_delta_seconds": p95,
        "regularity_ratio": round(reg, 6),
        "duplicate_timestamp_ratio": round(dup, 6),
        "backward_timestamp_ratio": round(backward, 6),
        "fractional_timestamp_ratio": round(frac, 6),
        "zero_range_ratio": None if zero_range is None else round(zero_range, 6),
        "median_true_range_bps": None if med_tr is None else round(med_tr, 6),
        "has_volume": has_volume,
    }
    if not ohlc_complete:
        # Preserve existing signatures for fully measured data while preventing
        # partial price measurements from sharing a complete sample's identity.
        mechanics["ohlc_sample_is_complete"] = False
    # Metrics come from the head sample only. When the file is longer than the
    # sample, a whole-file mechanics claim cannot be made, so the class fails
    # closed instead of presenting head-sample behaviour as file-wide fact.
    rows_sampled = int(len(df))
    partial_scan = rows > rows_sampled
    if dup > 0.01:
        mechanics_class = "repeated_timestamp_sequence"
    elif backward > 0.001:
        mechanics_class = "non_monotonic_sequence"
    elif med is not None and reg >= 0.95:
        mechanics_class = "fixed_cadence_like"
    elif med is not None:
        mechanics_class = "variable_cadence_like"
    else:
        mechanics_class = "unresolved"
    if partial_scan:
        mechanics_class = "partial_scan_unresolved"

    return SourceProfile(
        path=str(path), filename=path.name, symbol_hint=symbol, suffix_hint=suffix,
        rows=rows, columns=cols, has_volume=has_volume, sha256=digest,
        exact_duplicate_group=digest[:16], first_time=first, last_time=last,
        median_delta_seconds=med, p05_delta_seconds=p05, p95_delta_seconds=p95,
        regularity_ratio=reg, duplicate_timestamp_ratio=dup, backward_timestamp_ratio=backward,
        fractional_timestamp_ratio=frac, zero_range_ratio=zero_range,
        ohlc_sample_rows_measured=measured_rows, ohlc_sample_rows_unmeasured=unmeasured_rows,
        ohlc_sample_is_complete=ohlc_complete,
        median_true_range_bps=med_tr, volume_non_null_ratio=vol_ratio,
        mechanics_class=mechanics_class, mechanics_signature=stable_hash(mechanics)[:20],
        rows_sampled=rows_sampled, mechanics_is_partial_scan=partial_scan,
    )


def build_catalog(root: Path | Iterable[Path]) -> pd.DataFrame:
    profiles = [profile_csv(p).to_dict() for p in discover_csvs(root)]
    if not profiles:
        return pd.DataFrame()
    df = pd.DataFrame(profiles)
    counts = df.groupby("sha256")["sha256"].transform("size")
    df["exact_duplicate_count"] = counts.astype(int)
    return df.sort_values(["symbol_hint", "suffix_hint", "filename", "path"]).reset_index(drop=True)
