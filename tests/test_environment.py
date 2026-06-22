from causal_commons.environment import EnvConfig, apply_harvest, regrow


def test_regrow_increases_below_capacity_and_caps_at_capacity():
    cfg = EnvConfig()
    assert regrow(50.0, cfg) > 50.0
    assert regrow(cfg.capacity, cfg) <= cfg.capacity


def test_harvest_scaled_down_when_overdrawn():
    remaining, realized = apply_harvest(10.0, [6.0, 6.0, 6.0])
    assert abs(sum(realized) - 10.0) < 1e-9
    assert remaining == 0.0


def test_harvest_unscaled_when_within_stock():
    remaining, realized = apply_harvest(10.0, [2.0, 3.0, 1.0])
    assert realized == [2.0, 3.0, 1.0]
    assert abs(remaining - 4.0) < 1e-9
