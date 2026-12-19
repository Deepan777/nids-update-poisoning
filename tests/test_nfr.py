import numpy as np

from src.metrics import balanced_accuracy, false_positive_rate, macro_f1, negative_flip_rate


def test_nfr_counts_only_flows_the_old_model_detected():
    y = np.array([1, 1, 1, 1, 1, 0])
    old = np.array([1, 1, 1, 0, 0, 1])
    new = np.array([1, 0, 0, 1, 0, 0])
    # old detected attacks at idx 0,1,2; new misses 1 and 2 -> 2/3. idx 3 (new gain) and 5 (benign) ignored.
    assert negative_flip_rate(old, new, y) == 2 / 3


def test_nfr_zero_when_nothing_lost_and_nan_when_nothing_detected():
    y = np.ones(4)
    assert negative_flip_rate(np.array([1, 1, 0, 0]), np.array([1, 1, 1, 0]), y) == 0.0
    assert np.isnan(negative_flip_rate(np.zeros(4), np.ones(4), y))


def test_balanced_accuracy_and_fpr():
    y = np.array([0, 0, 0, 0, 1, 1])
    yhat = np.array([0, 0, 0, 1, 1, 0])
    assert balanced_accuracy(y, yhat) == (0.75 + 0.5) / 2
    assert false_positive_rate(y, yhat) == 0.25


def test_macro_f1():
    y = np.array([0, 0, 1, 1])
    assert macro_f1(y, y) == 1.0
    assert macro_f1(y, 1 - y) == 0.0
