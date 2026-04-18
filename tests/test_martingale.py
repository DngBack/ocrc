from oscrc.monitoring.conformal_martingale import PowerMartingale


def test_power_martingale_positive_and_reset():
    m = PowerMartingale(beta=0.05)
    v = m.update(0.5)
    assert v > 0
    m.reset()
    assert m.value == 1.0
