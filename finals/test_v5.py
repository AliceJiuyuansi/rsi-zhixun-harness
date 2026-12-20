"""Verify new readouts, train-only boundary, feature cache and drift gates on v4 inputs."""
import argparse
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
# Pre-clock C menus, cache and thermal features belong to the frozen implementation.
sys.path.insert(0, str(Path(__file__).resolve().parent/"variants/lora_ver23/src"))
import baselines
# Pair the pre-clock signals API with its original two-argument decoder.
baselines.__path__.insert(0, str(Path(__file__).resolve().parent/"variants/lora_ver35/src/baselines"))
baselines.__path__.insert(0, str(Path(__file__).resolve().parent/"variants/lora_ver28/src/baselines"))
from baselines.model import Model
from baselines.predict import predict
import signals
import selector


def check(key, directory, checkpoints, tmp):
    base = Model.load(checkpoints / ("fit-" + key) / "checkpoint.npz")
    state = tmp / key
    state.mkdir()
    paths = []
    for name in ("train", "validation"):
        path = state / (name + ".jsonl")
        with (directory / key / "public" / path.name).open() as f:
            lines = list(itertools.islice(f, 49))
        path.write_text("".join(lines[:-1]))
        paths.append(path)
    data = SimpleNamespace(train_path=paths[0], validation_path=paths[1])
    train, val = signals.splits(base.meta, data, state)
    try:
        signals.fit(base, val, signals.PLANS[key]["A0"])
    except ValueError:
        pass
    else:
        raise AssertionError("validation accepted for fitting")
    parent = signals.measure(base, val)
    for action, spec in signals.PLANS[key].items():
        model = signals.fit(base, train, spec)
        path = state / (action + ".npz")
        model.save(path)
        loaded = Model.load(path)
        measured = signals.measure(loaded, val)
        assert np.isfinite(measured["worst_loss"])
        sample = json.loads(lines[0])["inputs"]
        output = predict(loaded, sample)["outputs"]
        got = [v["score"] for v in output] if key == "A" else output["value"]
        np.testing.assert_allclose(got, model.predict(val["x"])[0], rtol=1e-8, atol=1e-8)
        menu, obs = signals.menu(loaded.meta, train["sha256"], measured, [], 2)
        assert action not in menu and "A8" in menu
        calls = []
        reply = SimpleNamespace(text='{"choice":"X"}', call_id="mock", response={})
        choice, why = selector.choose(SimpleNamespace(model=lambda *a, **kw: reply,
                                     max_output_tokens=40), obs, calls)
        assert why and choice in menu and len(calls) == 1
    with paths[1].open("a") as f:
        f.write(lines[-1])
    new_train, new_val = signals.splits(base.meta, data, state)
    assert val["sha256"] != new_val["sha256"] and train["sha256"] == new_train["sha256"]
    assert val["ids"] == new_val["ids"][:-1]
    np.testing.assert_array_equal(val["y"], new_val["y"][:-1])
    if key == "C":
        # C re-computes uncached flight moments. One float64 ULP can vary
        # across allocations. Require exact base inputs and stable predictions.
        width = len(base.meta["paths"])
        before, after = val["x"], new_val["x"][:-1]
        np.testing.assert_array_equal(before[:, :width], after[:, :width])
        np.testing.assert_array_max_ulp(before[:, width:], after[:, width:], maxulp=1)
        np.testing.assert_allclose(loaded.predict(before), loaded.predict(after), rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_array_equal(val["x"], new_val["x"][:-1])
    for split in (new_train, new_val):
        assert split["cache_hits"] == (48 if key in ("A", "B") else 0)
    assert signals.guard(parent, parent)
    assert not signals.guard(parent, {"worst_loss": 2*parent["worst_loss"] + 1})
    assert "signal_v5" not in base.meta
    print(key, "train boundary, all choices, reload, fallback, split change and worst-group gate OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoints", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        for key in "ABC":
            check(key, args.data, args.checkpoints, Path(tmp))
