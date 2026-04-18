import numpy as np

from oscrc.prediction_sets.class_threshold_set import class_threshold_set, true_label_miss_loss


def test_monotone_lambda_superset():
    p = np.array([0.7, 0.2, 0.1])
    s_high = class_threshold_set(p, 0.6, fallback_argmax=False)
    s_low = class_threshold_set(p, 0.15, fallback_argmax=False)
    assert s_high.issubset(s_low)


def test_miss_loss_in_set():
    p = np.array([0.9, 0.1])
    assert true_label_miss_loss(p, 0, 0.5) == 0.0


def test_miss_loss_out_of_set():
    p = np.array([0.1, 0.9])
    assert true_label_miss_loss(p, 0, 0.5, fallback_argmax=False) == 1.0
