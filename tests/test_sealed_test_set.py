"""Decision 12: the fresh test set stays sealed until the final run."""
import json
import pathlib
import re
import sys
from importlib import import_module

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from graspwarn import store  # noqa: E402

SEALED = "12_fresh_test"
# Files allowed to name the sealed set. The final-run script gets added here only when it's written,
# after every compared method is frozen and committed.
ALLOWED = {"experiments/12_fresh_test.py", "graspwarn/store.py", "tests/test_sealed_test_set.py"}


def test_loader_refuses_sealed_set(monkeypatch):
    monkeypatch.delenv(store.UNSEAL_ENV, raising=False)
    with pytest.raises(store.SealedError):
        store.load_attempt(SEALED, "f0000")
    with pytest.raises(store.SealedError):
        store.read_index(SEALED)
    assert SEALED not in store.list_experiments()


def test_unsealing_needs_the_exact_name(monkeypatch):
    monkeypatch.setenv(store.UNSEAL_ENV, "1")
    with pytest.raises(store.SealedError):
        store.check_unsealed(SEALED)
    monkeypatch.setenv(store.UNSEAL_ENV, SEALED)
    store.check_unsealed(SEALED)                 # no error


def test_no_other_code_mentions_the_sealed_set():
    files = [p for d in ("experiments", "graspwarn", "tests") for p in (ROOT / d).rglob("*.py")] + [ROOT / "app.py"]
    offenders = [str(p.relative_to(ROOT)) for p in files
                 if SEALED in p.read_text() and str(p.relative_to(ROOT)) not in ALLOWED]
    assert not offenders, f"only {sorted(ALLOWED)} may reference runs/{SEALED}: {offenders}"


def test_fresh_seeds_do_not_overlap_earlier_sets():
    gen = import_module("12_fresh_test")
    earlier = [import_module("03_pilot").MASTER_SEED, import_module("05_dataset").MASTER_SEED]
    assert gen.MASTER_SEED not in earlier
    assert gen.ENV_SEED_OFFSET >= 10_000         # earlier sets reset the env with seeds 0..999


def test_seal_matches_data_and_code():
    seal_path = ROOT / "results" / f"{SEALED}_seal.json"
    if not seal_path.exists() or not (store.RUNS / SEALED).exists():
        pytest.skip("fresh test set not generated on this machine")
    gen = import_module("12_fresh_test")
    seal = json.loads(seal_path.read_text())
    fp, n = gen.fingerprint(store.RUNS / SEALED)
    assert (fp, n) == (seal["fingerprint_sha256"], seal["n_files"]), "sealed data was modified"
    for f, h in seal["generation_code_sha256"].items():
        assert gen.sha256(ROOT / f) == h, f"{f} changed since the fresh set was generated"
