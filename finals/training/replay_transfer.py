"""Five-block CPU comparison on public data. Scripted choices, no model service."""
from state_check_v36 import state_ok
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {"v52": {"B":"A2", "C":"A12"},
            "v51": {"B":"A2", "C":"A12"},
            "v50": {"B":"A2", "C":"A12"},
            "v49": {"B":"A2", "C":"A12"},
            "v48": {"B":"A2", "C":"A12"},
            "v47": {"B":"A2", "C":"A12"},
            "v46": {"B":"A2", "C":"A12"},
            "v45": {"B":"A2", "C":"A12"},
            "v44": {"B":"A2", "C":"A12"},
            "v43": {"B":"A2", "C":"A12"},
            "v42": {"B":"A2", "C":"A12"},
            "v41": {"B":"A2", "C":"A12"},
            "v40": {"B":"A2", "C":"A12"},
            "v39": {"B":"A2", "C":"A12"},
            "v38": {"B":"A2", "C":"A12"},
            "v37": {"B":"A2", "C":"A1"},
            "v36": {"B":"A2", "C":"A1"},
            "v35": {"B":"A2", "C":"A1"},
            "v34": {"B":"A2", "C":"A1"},
            "v33": {"B":"A2", "C":"A1"},
            "v32": {"B":"A2", "C":"A1"},
            "v31": {"B":"A2", "C":"A7"},
            "v30": {"B":"A2", "C":"A7"},
            "v29": {"B":"A2", "C":"A7"},
            "v28": {"B":"A2", "C":"A7"},
            "v27": {"B":"A2", "C":"A7"},
            "v26": {"B":"A2", "C":"A7"},
            "v25": {"B":"A2", "C":"A7"},
            "v24": {"B":"A2", "C":"A7"},
            "v23": {"B":"A2", "C":"A7"},
            "v22": {"B":"A2", "C":"A7"},
            "v21": {"B":"A2", "C":"A7"},
            "v20": {"B":"A2", "C":"A7"},
            "v19": {"B":"A2", "C":"A7"},
            "v18": {"B":"A2", "C":"A7"},
            "v17": {"B":"A2", "C":"A7"},
            "v16": {"B":"A2", "C":"A7"},
            "v15": {"B":"A2", "C":"A7"},
            "v14": {"B": "A2", "C": "A7"},
            "v13": {"B": "A2", "C": "A7"},
            "v12": {"B": "A2", "C": "A7"},
            "v11": {"B": "A2", "C": "A7"},
            "v10": {"B": "A2", "C": "A7"},
            "bgas": {"B": "A2", "C": "A7"}, "v9": {"B": "A2", "C": "A7"},
            "v8": {"B": "A2", "C": "A7"}, "v8-light": {"B": "A2", "C": "A0"},
            "v7": {"B": "A2", "C": "A7"}, "v7-light": {"B": "A2", "C": "A0"},
            "v5": {"B": "A0", "C": "A7"}, "strong": {"B": "A2", "C": "A7"},
            "light": {"B": "A0", "C": "A0"}}


def append(path, item):
    with path.open("a") as f:
        print(json.dumps(item, allow_nan=False), file=f)


def online_c(path, model, checkpoint, output, stage):
    """Score the v32 SDK entrypoint, including the student and all exact fallbacks."""
    import io
    from unittest.mock import patch
    from baselines.data import read_dataset
    from contest_harness.predict import serve_predictions
    from contest_submission import predict

    requests = [json.dumps(dict(task="regression", inputs=json.loads(line)["inputs"]))+"\n"
                for line in path.read_bytes().splitlines()]
    out = io.StringIO()
    with patch("contest_harness.predict.model_dir", return_value=checkpoint.parent):
        start = time.process_time()
        serve_predictions(predict, requests, out)
        seconds = time.process_time()-start
    result = np.array([json.loads(s)["outputs"]["value"] for s in out.getvalue().splitlines()])
    data = read_dataset(path, "regression", [], extend="signal_v5" in model.meta)
    teacher = model.predict(data["x"])
    if result.shape != teacher.shape or not np.isfinite(result).all():
        raise ValueError("invalid online C predictions")
    err = result-data["y"]
    append(output/"online.jsonl", dict(stage=stage, n=len(err), checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                        response=hashlib.sha256(out.getvalue().encode()).hexdigest(),
                                        error=err.tolist(), delta=(result-teacher).tolist()))
    return dict(rmse=float(np.sqrt(np.mean(err**2))), mae=float(np.mean(abs(err))),
                bias=float(err.mean()), teacher_rmse=float(np.sqrt(np.mean((teacher-data["y"])**2))),
                max_abs_delta=float(np.max(abs(teacher-result))), prediction_cpu=seconds)


def replay(data, policy, output, tmp, tail=390, callback=None, sparse=False, held_device=None,
           schedule="sparse", online_v31=False):
    archive = "lora_ver5.zip" if policy == "v5" else "lora_ver6.zip"
    if policy.startswith("v7"):
        archive = "lora_ver7.zip"
    if policy.startswith("v8"):
        archive = "lora_ver8.zip"
    if policy in ("bgas", "v9"):
        archive = "lab60_bgas.zip" if policy == "bgas" else "lora_ver9.zip"
    if policy in ("v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52"):
        archive = "lora_ver" + policy[1:] + ".zip"
    path = ROOT/"dist"/archive
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if f"{digest}  {archive}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("rebuild the matching release archive first")
    output.mkdir(parents=True, exist_ok=False)
    (output/"zip.sha256").write_text(digest)
    with ZipFile(path) as z:
        z.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import baselines
    # Only the offline starting-point trainer lives outside the submitted ZIP.
    baselines.__path__.append(str(ROOT/"src/baselines"))
    from baselines.data import read_dataset
    from baselines.model import Model
    from baselines.train import metrics, train_run
    from replay_host import LocalRun

    if callback is not None and not sparse:
        work = tmp/"A"
        work.mkdir()
        source = data/"A/public"
        train, val = source/"train.jsonl", source/"validation.jsonl"
        train_run(str(data/"A/baselines/configs/A.json"), train, val, work/"fit")
        host = LocalRun(work, "A", policy, work/"fit/checkpoint.npz", train, val)
        for _ in range(2):
            rec = host.step(callback)["configuration"]
            assert len(host.queries) == 1 and len(host.candidates) <= 1 and state_ok(rec)
            append(output/"rounds.jsonl", rec)
        model = Model.load(host.parent)
        test = read_dataset(val, "classification", model.meta["classes"], extend="signal_v5" in model.meta)
        append(output/"scores.jsonl", dict(task="A", stage=1, n=len(test["y"]), **metrics(model, test)))
    tasks = [("C", 63)] if sparse else [("C", 63), ("B", tail)]
    for task, size in tasks:
        work = tmp/task
        work.mkdir()
        source = data/task/"public"
        raw = (source/"train.jsonl").read_bytes().splitlines(keepends=True)
        if held_device is not None:
            if not sparse or task != "C" or held_device not in range(4):
                raise ValueError("explicit outer devices require the sparse C protocol")
            y = np.asarray([row["answer"] for row in map(json.loads, raw)])
            units = np.split(np.arange(len(raw)), np.flatnonzero(np.diff(y) > 0)+1)
            if len(units) != 4 or min(map(len, units)) < 25:
                raise ValueError("expected four complete v4 training devices")
            # Reorder only the offline file split. The harness sees no device or row index.
            indices = np.concatenate([g for i, g in enumerate(units) if i != held_device]+[units[held_device]])
            raw = [raw[i] for i in indices]
            size = len(units[held_device])
        holdout = raw[-size:]
        if sparse:
            if schedule == "sparse":
                subset = np.linspace(0, size-1, 25).round().astype(int)
            else:
                start = {"early": 0, "middle": (size-25)//2, "late": size-25}[schedule]
                subset = range(start, start+25)
            holdout = [holdout[i] for i in subset]
        chunks = np.array_split(np.arange(len(holdout)), 5)
        train, val = work/"train.jsonl", work/"validation.jsonl"
        train.write_bytes(b"".join(raw[:-size]))
        if held_device is not None:
            append(output/"fold.jsonl", dict(held_device=held_device, train=hashlib.sha256(train.read_bytes()).hexdigest(),
                                              scored=hashlib.sha256(b"".join(holdout)).hexdigest()))
        val.write_bytes((source/"validation.jsonl").read_bytes())
        config = data/task/"baselines/configs"/(task+".json")
        train_run(str(config), train, val, work/"fit")
        host = LocalRun(work, task, policy, work/"fit/checkpoint.npz", train, val)

        def choose(frame):
            menu = json.loads(frame["messages"][-1]["content"])["choices"]
            if policy in ("v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52") and task == "C":
                return next(k for k in ("clock", "arrival", "lifetime", "dynamic", "typed", "carry", "joint", "offset", "hold") if k in menu)
            if policy in ("v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31") and task == "C":
                return next(k for k in ("typed", "pooled", "population", "guarded", "joint", "offset", "hold") if k in menu)
            action = POLICIES[policy][task]
            if policy in ("v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52") and "A8" not in menu:
                import selector
                obs = json.loads(frame["messages"][-1]["content"])
                obs.setdefault("signal", "hold")
                if task == "C" and obs.get("signal") == "update":
                    obs["choices"] = {action: None}
                action = selector.names(obs).get(action, "hold")
            if action not in menu:
                if policy in ("v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52") and "hold" in menu:
                    action = "hold"
                else:
                    action = "A8" if "A8" in menu else next(iter(menu))
            return {"choice": action}

        last_adopted = 0
        for index, block in enumerate(chunks):
            if index:
                last = chunks[index-1]
                with train.open("ab") as ft, val.open("ab") as fv:
                    for pos, row in enumerate(last):
                        (fv if pos % 5 == 0 else ft).write(holdout[row])
            # Initial holds have no frozen projection to match against.
            # Check both states explicitly, including delayed first fits.
            anchored = "signal_v5" in Model.load(host.parent).meta
            for retry in range(2):
                start = time.process_time()
                rec = host.step(callback or choose)["configuration"]
                cpu = time.process_time()-start
                assert len(host.queries) == 1 and len(host.candidates) <= 1 and state_ok(rec)
                # Historical v32 can veto a valid candidate due to differing
                # teacher and serving RMSE. A veto on v33 is a regression.
                assert (policy == "v32" and task == "C" and rec["outcome"] == "host_veto") or rec["outcome"] in {"adopt", "hold", "worst_hold", "duplicate_hold", "drift_hold",
                                          "active_hold", "forward_hold", "invalid_hold"}
                if index and not retry and policy != "v5":
                    expected = len(last)-len(last[::5]) if anchored else 0
                    if policy in ("v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52") and task == "C" and anchored:
                        # Count all outstanding training releases since adoption.
                        expected = sum(len(g)-len(g[::5]) for g in chunks[last_adopted:index])
                    assert rec["new_train"] == expected
                    assert rec["new_validation"] == (len(last[::5]) if anchored else 0)
                if rec["model_adopted"]:
                    # A provisional readout is visible for predictions but
                    # leaves all fresh observations due for a permanent fit.
                    chosen = rec["results"][rec["choice"]] if policy in ("v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52") and task == "C" else {}
                    if policy in ("v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52") and task == "C" and chosen.get("provisional"):
                        current = Model.load(host.parent).meta["signal_v5"]
                        assert "posterior" not in current and current.get("renewal")
                        assert chosen["review"]["rate"]["overlay"]
                    else:
                        last_adopted = index
                state = sum(f.stat().st_size for f in host.state.rglob("*") if f.is_file())
                append(output/"rounds.jsonl", dict(rec, state_bytes=state, cpu=cpu))
            future = work/"next.jsonl"
            future.write_bytes(b"".join(holdout[i] for i in block))
            selected = Model.load(host.parent)
            if task == "C" and (policy in ("v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52") or (online_v31 and policy == "v31")):
                result = online_c(future, selected, host.parent, output, index+1)
            else:
                result = metrics(selected, read_dataset(future, "regression", [], extend="signal_v5" in selected.meta))
            append(output/"scores.jsonl", dict(task=task, stage=index+1, n=len(block), **result))
            print(task, index+1, result)
        if callback is not None:
            future.write_bytes(b"".join(holdout))
            selected = Model.load(host.parent)
            if task == "C" and (policy in ("v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52") or (online_v31 and policy == "v31")):
                final = online_c(future, selected, host.parent, output, "last")
            else:
                final = metrics(selected, read_dataset(future, "regression", [], extend="signal_v5" in selected.meta))
            append(output/"last.jsonl", dict(task=task, n=len(holdout), **final))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tail", type=int, choices=[390, 780], default=390)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        replay(args.data, args.policy, args.output, Path(temp), args.tail)
