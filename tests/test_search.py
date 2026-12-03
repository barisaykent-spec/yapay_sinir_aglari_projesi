import json

import numpy as np

from ysa.search import (
    MANUAL_CONFIGS, SEARCH_SPACE, load_configs, sample_random_configs, save_configs,
)
from ysa.train import TrainConfig


def _diff(a: TrainConfig, b: TrainConfig) -> set[str]:
    da, db = a.to_dict(), b.to_dict()
    return {k for k in da if k != "name" and da[k] != db[k]}


def test_manual_m1_matches_spec():
    m1 = MANUAL_CONFIGS["M1"]
    assert (m1.optimizer, tuple(m1.hidden), m1.scaler, m1.lr, m1.weight_decay, m1.scheduler) == \
        ("adamw", (32,), "standard", 1e-3, 1e-4, True)
    assert (m1.batch_size, m1.dropout, m1.activation, m1.clip, m1.momentum) == (64, 0.0, "relu", False, 0.9)


def test_manual_single_factor():
    m1 = MANUAL_CONFIGS["M1"]
    expected = {"M2": {"optimizer"}, "M3": {"optimizer"}, "M4": {"scaler"},
                "M5": {"hidden"}, "M6": {"scheduler"}}
    assert set(MANUAL_CONFIGS) == {"M1", *expected}
    for k, fields in expected.items():
        assert _diff(MANUAL_CONFIGS[k], m1) == fields, k
    assert MANUAL_CONFIGS["M2"].optimizer == "adam"
    assert MANUAL_CONFIGS["M3"].optimizer == "sgd"
    assert MANUAL_CONFIGS["M4"].scaler == "minmax"
    assert tuple(MANUAL_CONFIGS["M5"].hidden) == (64, 32)
    assert MANUAL_CONFIGS["M6"].scheduler is False


def test_random_configs_balanced():
    r = sample_random_configs(31088)
    assert list(r) == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert [c.optimizer for c in r.values()] == ["sgd", "sgd", "adam", "adam", "adamw", "adamw"]
    for c in r.values():
        lo, hi = (1e-3, 1e-1) if c.optimizer == "sgd" else (1e-4, 1e-2)
        assert lo <= c.lr <= hi
        assert tuple(c.hidden) in [tuple(h) for h in SEARCH_SPACE["hidden"]]
        assert c.activation in SEARCH_SPACE["activation"]
        assert c.weight_decay in SEARCH_SPACE["weight_decay"]
        assert c.batch_size in SEARCH_SPACE["batch_size"]
        assert c.scaler in SEARCH_SPACE["scaler"]
        assert c.dropout in SEARCH_SPACE["dropout"]
        assert c.clip in SEARCH_SPACE["clip"]
        assert c.scheduler is True and c.momentum == 0.9
    assert r == sample_random_configs(31088)
    assert r != sample_random_configs(1)


def test_save_load_roundtrip(tmp_path):
    p = tmp_path / "c.json"
    save_configs(MANUAL_CONFIGS, p)
    assert json.loads(p.read_text())["M5"]["hidden"] == [64, 32]
    assert load_configs(p) == MANUAL_CONFIGS
