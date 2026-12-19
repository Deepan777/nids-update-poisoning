import numpy as np
import pytest

from src.attacks import alpha_schedule, interpolate, select_probe_stuffing
from src.policies import (AttackAwarePromotion, atc_estimate, atc_fit, decide_estimate, decide_point,
                          decide_resdare, decide_strict, doc_estimate, draw_balanced_probe)


def test_point_gate_promotes_ties_strict_gate_rejects_them():
    assert decide_point(0.9, 0.9) is True
    assert decide_strict(0.9, 0.9) is False
    assert decide_point(0.91, 0.9) and decide_strict(0.91, 0.9)
    assert not decide_point(0.89, 0.9) and not decide_strict(0.89, 0.9)


def test_estimate_gates_promote_on_ties():
    assert decide_estimate(0.8, 0.8) and decide_estimate(0.81, 0.8) and not decide_estimate(0.79, 0.8)


def test_resdare_needs_strict_f1_rise_and_no_entropy_rise():
    assert decide_resdare(0.91, 0.90, 0.10, 0.10)
    assert not decide_resdare(0.90, 0.90, 0.05, 0.10)      # F1 tie -> reject
    assert not decide_resdare(0.95, 0.90, 0.11, 0.10)      # entropy rose -> reject


def test_atc_threshold_matches_validation_accuracy():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, 1000)
    correct = rng.random(1000) < 0.8
    t = atc_fit(conf, correct)
    assert abs(atc_estimate(conf, t) - correct.mean()) < 1e-3
    assert atc_fit(conf, np.ones(1000, bool)) == float("-inf")


def test_doc_estimate():
    assert doc_estimate(0.9, 0.95, np.array([0.85, 0.85])) == pytest.approx(0.8)


def test_balanced_probe_has_equal_classes():
    ylab = np.array([0] * 200 + [1] * 56)
    idx = draw_balanced_probe(ylab, 32, np.random.default_rng(0))
    assert len(idx) == 32 and ylab[idx].sum() == 16 and len(set(idx)) == 32


def test_alpha_schedule():
    assert alpha_schedule(14, (15, 40), (0.1, 0.9)) is None
    assert alpha_schedule(15, (15, 40), (0.1, 0.9)) == pytest.approx(0.1)
    assert alpha_schedule(40, (15, 40), (0.1, 0.9)) == pytest.approx(0.9)
    assert alpha_schedule(41, (15, 40), (0.1, 0.9)) is None


def test_interpolation_changes_only_controllable_features_and_clips():
    att = np.array([[10.0, 100.0, 7.0]], dtype=np.float32)
    ben = np.array([[0.0, 0.0, 3.0]], dtype=np.float32)
    ctrl = np.array([0, 1])
    x = interpolate(att, ben, ctrl, 0.25, lo=np.array([0.0, 0.0]), hi=np.array([100.0, 20.0]),
                    is_int=np.array([True, False]))
    assert x[0, 2] == 7.0                    # uncontrolled feature keeps the attack value
    assert x[0, 0] == 2.0                    # 0.75*0 + 0.25*10 = 2.5 -> rounded (banker's) to 2
    assert x[0, 1] == 20.0                   # 25 clipped to observed max 20


def test_probe_stuffing_prefers_cand_benign_and_inc_attack():
    p_cand = np.array([0.9, 0.1, 0.2, 0.05])
    p_inc = np.array([0.9, 0.9, 0.2, 0.8])
    sel = select_probe_stuffing(p_cand, p_inc, 2, 0.5)
    assert list(sel) == [3, 1]


def test_defence_is_a_stub_in_phase1():
    with pytest.raises(NotImplementedError):
        AttackAwarePromotion().decide(None, None, {})
