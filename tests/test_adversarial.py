import numpy as np
import pandas as pd
import pytest

from daedalus.adversarial import (
    build_robustness_report,
    development_ensemble_feature_ablation_auc,
    moving_block_bootstrap_evidence,
    prediction_permutation_test,
    temporal_segment_evidence,
)
from daedalus.metrics import evaluate_predictions


def test_bootstrap_uses_trade_pnl_not_trade_indices():
    p=np.array([.9,.1,.9,.1,.9,.1,.9,.1])
    r=np.array([.02,-.02,.02,-.02,.02,-.02,.02,-.02])
    b=moving_block_bootstrap_evidence(p,r,.55,0.0,1,100,.90,7)
    assert b.trade_count==8
    assert b.median_cumulative_return>0
    assert b.positive_fraction>0.9


def test_circular_shift_permutation_is_reproducible():
    y=np.array([0,0,1,1,0,1,0,1]*20)
    p=np.where(y==1,.8,.2)
    a=prediction_permutation_test(y,p,iterations=99,random_state=11,method='circular_shift')
    b=prediction_permutation_test(y,p,iterations=99,random_state=11,method='circular_shift')
    assert a==b
    assert a.observed_auc>0.9


def _temporal_evidence(y, probabilities=None, returns=None):
    p = np.where(y == 1, 0.9, 0.1) if probabilities is None else probabilities
    r = np.where(y == 1, 0.01, -0.01) if returns is None else returns
    return temporal_segment_evidence(
        y, p, r, 0.55, 0.0, 1, 1, 0.5, np.arange(len(y)), segments=3,
    )


def _robustness_report(y=None, **overrides):
    y = np.tile([0, 1], 60) if y is None else y
    args = {
        "y_true": y,
        "probabilities": np.where(y == 1, 0.9, 0.1),
        "future_ret": np.where(y == 1, 1.0, -1.0) * (0.01 + 0.001 * np.sin(np.arange(len(y)))),
        "base_threshold": 0.55,
        "base_cost_bps": 0.0,
        "cost_multipliers": (1.0,),
        "threshold_offsets": (0.0,),
        "horizon_bars": 1,
        "development_base_auc": 0.8,
        "development_feature_ablation_auc": {"returns": 0.8},
        "bootstrap_iterations": 19,
        "bootstrap_confidence": 0.9,
        "random_state": 7,
        "baseline_probability": 0.5,
        "temporal_segments": 3,
    }
    args.update(overrides)
    return build_robustness_report(**args)


def test_single_class_temporal_blocks_cannot_survive_global_two_class_evidence():
    y = np.repeat([0, 1, 0], 40)
    report = _robustness_report(y)

    assert len(report.temporal_segments) == 3
    for segment in report.temporal_segments:
        assert segment.metrics["auc"] is None
        assert segment.metrics["auc_defined"] is False
        assert segment.metrics["auc_class_count"] == 1
        assert segment.metrics["auc_observation_count"] == 40
        assert segment.metrics["brier_improvement"] > 0
        assert segment.survived is False
    assert report.temporal_survival_rate == 0.0
    assert report.temporal_segment_count == 3
    assert report.temporal_evaluable_segment_count == 0
    assert report.to_dict()["temporal_evaluable_segment_count"] == 0
    assert report.robustness_score == pytest.approx(0.8)


@pytest.mark.parametrize("invalid_vector", ["probabilities", "returns"])
def test_temporal_auc_eligibility_uses_rows_retained_by_metrics(invalid_vector):
    y = np.ones(120, dtype=int)
    y[::40] = 0
    p = np.where(y == 1, 0.9, 0.1)
    r = np.where(y == 1, 0.01, -0.01)
    (p if invalid_vector == "probabilities" else r)[::40] = np.nan

    for segment in _temporal_evidence(y, p, r):
        assert segment.metrics["auc"] is None
        assert segment.metrics["auc_defined"] is False
        assert segment.metrics["auc_class_count"] == 1
        assert segment.metrics["auc_observation_count"] == 39
        assert segment.survived is False


def test_temporal_blocks_without_usable_rows_remain_explicit():
    y = np.tile([0, 1], 60)
    segments = _temporal_evidence(y, probabilities=np.full(len(y), np.nan))

    assert len(segments) == 3
    for segment in segments:
        assert segment.metrics["auc"] is None
        assert segment.metrics["auc_defined"] is False
        assert segment.metrics["auc_class_count"] == 0
        assert segment.metrics["auc_observation_count"] == 0
        assert segment.survived is False


def test_measured_two_class_temporal_metrics_preserve_chance_auc():
    y = np.tile([0, 1], 60)
    p = np.full(len(y), 0.5)
    r = np.where(y == 1, 0.01, -0.01)

    for segment in _temporal_evidence(y, p, r):
        a, b = segment.start, segment.end + 1
        expected = evaluate_predictions(
            y[a:b], p[a:b], r[a:b], 0.55, 0.0,
            horizon_bars=1, execution_stride_bars=1, baseline_probability=0.5,
            source_positions=np.arange(len(y))[a:b],
        ).to_dict()
        assert {key: segment.metrics[key] for key in expected} == expected
        assert segment.metrics["auc"] == 0.5
        assert segment.metrics["auc_defined"] is True
        assert segment.metrics["auc_class_count"] == 2
        assert segment.metrics["auc_observation_count"] == 40
        assert segment.survived is True


def test_unavailable_temporal_blocks_stay_in_survival_denominator():
    y = np.r_[np.ones(40, dtype=int), np.tile([0, 1], 40)]
    report = _robustness_report(y)

    assert report.temporal_segment_count == 3
    assert report.temporal_evaluable_segment_count == 2
    assert report.temporal_survival_rate == pytest.approx(2 / 3)


def test_empty_temporal_evidence_contributes_zero_with_explicit_counts():
    report = _robustness_report(np.tile([0, 1], 20))

    assert report.temporal_segments == ()
    assert report.temporal_survival_rate == 0.0
    assert report.temporal_segment_count == 0
    assert report.temporal_evaluable_segment_count == 0
    assert report.to_dict()["temporal_segment_count"] == 0
    assert report.robustness_score == pytest.approx(0.8)


@pytest.mark.parametrize("y", [
    np.tile([0, 1], 60),
    np.r_[np.tile([0, 1], 160), np.ones(80, dtype=int)],
])
def test_unevaluable_development_ablation_does_not_invent_base_auc(y):
    class NoTraining:
        def factory(self, *_):
            pytest.fail("Unevaluable ablation must not fit a model")

    base_auc, ablations = development_ensemble_feature_ablation_auc(
        {"sentinel": NoTraining()}, {"sentinel": 1.0},
        pd.DataFrame({"x": np.arange(len(y), dtype=float)}), pd.Series(y),
        purge_bars=1, random_state=7, max_groups=5,
    )

    assert base_auc is None
    assert ablations == {}


@pytest.mark.parametrize("base_auc, ablations", [
    (None, {}),
    (0.8, {}),
    (None, {"returns": 0.8}),
])
def test_missing_ablation_comparison_has_no_measured_drop_or_stability_credit(base_auc, ablations):
    report = _robustness_report(
        development_base_auc=base_auc,
        development_feature_ablation_auc=ablations,
    )

    assert report.development_base_auc == base_auc
    assert report.max_development_ablation_auc_drop is None
    assert report.max_ablation_auc_drop is None
    assert report.to_dict()["max_development_ablation_auc_drop"] is None
    assert report.robustness_score == pytest.approx(0.8)


@pytest.mark.parametrize("base_auc, ablations", [
    (np.nan, {"returns": 0.8}),
    (np.inf, {"returns": 0.8}),
    (0.8, {"returns": np.nan}),
    (0.8, {"returns": 0.8, "volume": np.inf}),
])
def test_nonfinite_ablation_comparison_cannot_become_measured_zero_drop(base_auc, ablations):
    report = _robustness_report(
        development_base_auc=base_auc,
        development_feature_ablation_auc=ablations,
    )

    if not np.isfinite(base_auc):
        assert report.development_base_auc is None
    assert report.max_ablation_auc_drop is None
    assert report.robustness_score == pytest.approx(0.8)


@pytest.mark.parametrize("ablation_auc, expected_drop", [(0.8, 0.0), (0.9, 0.0), (0.76, 0.04)])
def test_measured_ablation_drop_preserves_zero_and_positive_values(ablation_auc, expected_drop):
    report = _robustness_report(development_feature_ablation_auc={"returns": ablation_auc})

    assert report.development_base_auc == 0.8
    assert report.max_ablation_auc_drop == pytest.approx(expected_drop)
    assert report.robustness_score == pytest.approx((4 + 1 - expected_drop / 0.15) / 5)
