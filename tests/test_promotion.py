import numpy as np

from daedalus.adversarial import build_robustness_report
from daedalus.config import PromotionConfig
from daedalus.promotion import decide


def test_promotion_requires_every_gate():
    m={"auc":0.60,"brier_improvement":0.01,"sharpe":1.0,"max_drawdown":0.10,"profit_factor":1.4,"trade_count":100}
    d=decide(m,0.05,0.10,0.8,PromotionConfig(),bootstrap_median_return=0.01,bootstrap_positive_fraction=0.8,execution_safe_identity=True)
    assert d.promoted
    m["trade_count"]=1
    d=decide(m,0.05,0.10,0.8,PromotionConfig(),bootstrap_median_return=0.01,bootstrap_positive_fraction=0.8,execution_safe_identity=True)
    assert not d.promoted and "trade_count" in d.failed


def test_promotion_rejects_explicitly_unavailable_ablation_evidence():
    metrics = {
        "auc": 0.60, "brier_improvement": 0.01, "sharpe": 1.0,
        "max_drawdown": 0.10, "profit_factor": 1.4, "trade_count": 100,
    }
    decision = decide(
        metrics, 0.05, 0.10, 0.8, PromotionConfig(),
        bootstrap_median_return=0.01, bootstrap_positive_fraction=0.8,
        execution_safe_identity=True, max_feature_ablation_auc_drop=None,
    )

    assert not decision.promoted
    assert decision.failed == ("feature_ablation_auc_drop",)


def test_promotion_preserves_measured_zero_ablation_drop():
    metrics = {
        "auc": 0.60, "brier_improvement": 0.01, "sharpe": 1.0,
        "max_drawdown": 0.10, "profit_factor": 1.4, "trade_count": 100,
    }
    decision = decide(
        metrics, 0.05, 0.10, 0.8, PromotionConfig(),
        bootstrap_median_return=0.01, bootstrap_positive_fraction=0.8,
        execution_safe_identity=True, max_feature_ablation_auc_drop=0.0,
    )

    assert decision.promoted
    assert "feature_ablation_auc_drop" in decision.passed


def test_unavailable_robustness_report_reaches_promotion_as_failed_evidence():
    y = np.repeat([0, 1, 0], 40)
    report = build_robustness_report(
        y_true=y, probabilities=np.where(y == 1, 0.9, 0.1),
        future_ret=np.where(y == 1, 1.0, -1.0) * (0.01 + 0.001 * np.sin(np.arange(len(y)))),
        base_threshold=0.55, base_cost_bps=0.0,
        cost_multipliers=(1.0,), threshold_offsets=(0.0,), horizon_bars=1,
        development_base_auc=None, development_feature_ablation_auc={},
        bootstrap_iterations=19, bootstrap_confidence=0.9, random_state=7,
    )
    metrics = {
        "auc": 0.60, "brier_improvement": 0.01, "sharpe": 1.0,
        "max_drawdown": 0.10, "profit_factor": 1.4, "trade_count": 100,
    }
    decision = decide(
        metrics, 0.05, 0.10, 0.8, PromotionConfig(),
        robustness_score=report.robustness_score,
        worst_cost_return=report.worst_cost_return,
        cost_survival_rate=report.cost_survival_rate,
        threshold_survival_rate=report.threshold_survival_rate,
        bootstrap_median_return=report.bootstrap.median_cumulative_return,
        bootstrap_positive_fraction=report.bootstrap.positive_fraction,
        temporal_survival_rate=report.temporal_survival_rate,
        max_feature_ablation_auc_drop=report.max_ablation_auc_drop,
        regime_survival_rate=1.0, mean_ensemble_disagreement=0.0,
        execution_safe_identity=True, holdout_protocol_clean=True,
    )

    assert not decision.promoted
    assert set(decision.failed) == {"temporal_survival_rate", "feature_ablation_auc_drop"}
