"""Coverage of transfer and state invariants with public v4 rows and no API calls."""
import argparse
import base64
import zlib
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
from baselines.data import decode_signal, read_dataset
import drift
import signals


def check_signed_planes():
    # Exercise every low/high byte pair, including both signed extremes.
    for start in range(0, 65536, 20480):
        values = np.arange(start, start+20480).astype("<i2")
        payload = values.view("u1").reshape(-1, 2).T.tobytes()
        row = dict(ims_i16le_planes=base64.b64encode(zlib.compress(payload)).decode(),
                   rms_relative=1., rms_recent=1.)
        np.testing.assert_array_equal(decode_signal(row), values/1000.)


def check(root, task, tmp):
    base = root/task/"public"
    paths = [tmp/f"{task}-{name}.jsonl" for name in ("train", "validation")]
    data = SimpleNamespace(train_path=paths[0], validation_path=paths[1])
    chunks = []
    for path, name in zip(paths, ("train", "validation")):
        with (base/(name+".jsonl")).open("rb") as f:
            chunks.append([line for i, line in enumerate(f) if i % (15 if task == "B" else 2) == 0][:120])
        path.write_bytes(b"".join(chunks[-1][:-4]))
    init = read_dataset(paths[0], "regression", [])
    parent = Model("regression", init["paths"], [], init["x"], init["y"], hidden=12)
    parent.meta["profile"] = task
    parent.fit(init["x"], init["y"], 1)
    state = tmp/task
    state.mkdir()
    train, val = drift.splits(parent, data, state)
    first = signals.fit(parent, train, signals.PLANS[task]["A0"])
    if task == "C":
        assert first.meta["epochs"] == parent.meta["epochs"] + 2
        assert first.meta["steps"] == parent.meta["steps"] + 2*((len(train["y"])-1)//parent.meta["batch_size"]+1)
        head = first.meta["signal_v5"]
        outside = np.array([[-100., 100.], [100., -100.]])
        edges = outside.clip(head["lower"], head["upper"])
        np.testing.assert_array_equal(drift._thermal_kernel(outside, head), drift._thermal_kernel(edges, head))
    drift.save_projection(first, (train, val))
    for i, path in enumerate(paths):
        path.write_bytes(b"".join(reversed(chunks[i])))
    t, v = drift.splits(first, data, state)
    for split in (t, v):
        assert split["new"].sum() == 4 and split["new"][:4].all()
        assert split["cache_hits"] == len(split["y"])-4
    try:
        drift.fit(first, v, drift.ADAPT[task]["A0"])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted validation rows")
    original = first.predict(val["x"])
    raw = read_dataset(paths[1], "regression", [], extend=True)
    assert v["ids"] == raw["ids"]
    np.testing.assert_array_equal(v["y"], raw["y"])
    for action, spec in drift.ADAPT[task].items():
        candidate = signals.fit(first, t, spec)
        if task == "C":
            assert candidate.meta["steps"] == first.meta["steps"]
            assert candidate.meta["signal_v5"]["anchor"] == first.meta["signal_v5"]["anchor"]
            projected = np.array([[0., 0.], [25., .01], [75., .02]])
            assert np.max(abs(drift.corrected(candidate.meta, projected)-projected[:, 0].clip(
                0, head["max_rul"]))) <= 5.00000001
        file = tmp/f"{task}-{action}.npz"
        candidate.save(file)
        loaded = Model.load(file)
        np.testing.assert_allclose(loaded.predict(raw["x"]), drift.corrected(loaded.meta, v["x"]),
                                   atol=1e-8, rtol=1e-8)
        assert signals.measure(loaded, v)["fresh_n"] == 4
        assert np.isfinite(loaded.predict(raw["x"])).all()
        np.testing.assert_array_equal(first.predict(val["x"]), original)
    drift.save_projection(first, (t, v))
    same_t, same_v = drift.splits(first, data, state)
    assert same_t["new"].sum() == same_v["new"].sum() == 4
    metrics = signals.measure(first, same_v)
    opts, _ = drift.menu(first.meta, t["sha256"], metrics,
                         [dict(train=t["sha256"], choice="A0", steps=1, accepted=False)], 4, 4)
    assert "A0" not in opts and "A8" in opts and len(opts) == 2
    (state/"train-projection.npz").write_bytes(b"bad")
    invalid, _ = drift.splits(first, data, state)
    assert invalid["cache_hits"] == 0 and not invalid["new"].any()
    parent_score = dict(rmse=10, historic_rmse=9, fresh_rmse=18)
    assert drift.gate(parent_score, dict(rmse=10.01, historic_rmse=9.1, fresh_rmse=11))
    assert not drift.gate(parent_score, dict(rmse=10.4, historic_rmse=9.5, fresh_rmse=12))
    assert not drift.gate(parent_score, dict(rmse=9.9, historic_rmse=8, fresh_rmse=25))
    print(task, "split isolation, incremental calibration, reload, reorder, retry, cache failure and gate OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    check_signed_planes()
    with TemporaryDirectory() as tmp:
        for task in "BC":
            check(args.data, task, Path(tmp))
