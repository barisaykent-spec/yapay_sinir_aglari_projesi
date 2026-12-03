from ysa.config import BASE_SEED, derive_seeds, TRAINING, PATHS


def test_base_seed_from_student_number():
    assert BASE_SEED == 29058 + 2026 == 31084


def test_derive_seeds_values():
    s = derive_seeds(31084)
    assert s["python"] == s["numpy"] == s["torch"] == 31084
    assert s["split"] == 31085
    assert s["outer_cv"] == 31086
    assert s["inner_cv"] == 31087
    assert s["random_search"] == 31088
    assert s["monitor"] == 31089
    assert s["bootstrap"] == 31090
    assert s["final_init"] == [31084, 31091, 31092]


def test_derive_seeds_deterministic():
    assert derive_seeds(31084) == derive_seeds(31084)
    assert derive_seeds(1)["split"] == 2


def test_training_constants():
    assert TRAINING["max_epochs"] == 150
    assert TRAINING["es_patience"] == 15
    assert TRAINING["monitor_frac"] == 0.15
    assert TRAINING["sched_factor"] == 0.5
    assert TRAINING["sched_patience"] == 5
    assert TRAINING["min_lr"] == 1e-5
    assert TRAINING["threshold"] == 0.5
    assert TRAINING["n_splits"] == 3


def test_paths_relative_to_repo():
    assert (PATHS.root / "pyproject.toml").exists()
    assert PATHS.results == PATHS.root / "results"
