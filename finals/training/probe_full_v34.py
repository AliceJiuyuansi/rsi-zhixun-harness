"""Full public C starter, first action, and second decision before any new labels.

Without --execute, test all scripted cold actions independently. Live mode
uses the actual selection twice on unchanged training and validation data.
Optional --brief adds another independent pair with maintenance context.
The public validation RMSE is not an estimate of the official S1 score.
"""
from argparse import ArgumentParser
from hashlib import sha256
from state_check_v36 import state_ok
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from context_v21 import contextual
from evaluate_v15 import service
from replay_transfer import ROOT, append


COLD = ("lifetime", "health", "curve", "robust")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def starter(data, work, reference):
    # Import the unmodified official trainer in its own process, before any
    # submitted baseline modules are imported. Do not resume old weights.
    base = data/"C"/"baselines"
    train, val = (data/"C"/"public"/f"{s}.jsonl" for s in ("train", "validation"))
    config = base/"configs"/"C.json"
    proc = subprocess.run([sys.executable, "-B", base/"train.py", "--profile", config,
                           "--train", train, "--validation", val, "--output", work],
                          stdout=subprocess.PIPE, check=True)
    report = json.loads(proc.stdout)
    path = work/"checkpoint.npz"
    if (report["parent_checkpoint_sha256"] is not None or report["initial_steps"]
            or report["initial_epochs"] or report["profile"] != "C"):
        raise ValueError("expected freshly trained C starter")
    for key, file in (("profile", config), ("train", train), ("validation", val), ("checkpoint", path)):
        if report[key+"_sha256"] != "sha256:"+digest(file):
            raise ValueError("official training digest mismatch")
    if reference and digest(path) != digest(reference):
        raise ValueError("different starting checkpoint")
    return train, val, path, report


def run(args, tmp):
    archive = ROOT/"dist"/f"lora_ver{args.version}.zip"
    stamp = digest(archive)
    if f"{stamp}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified archive")
    train, val, initial, report = starter(args.data, tmp/"fit", args.starter)
    with ZipFile(archive) as package:
        package.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import baselines
    # replay_host imports metrics, even though v34 always scores via the SDK.
    baselines.__path__.append(str(ROOT/"src/baselines"))
    from baselines.model import checkpoint_digest
    from replay_host import LocalRun, c_candidate_score, online_c_host
    import decision
    if decision.VERSION != archive.stem or not online_c_host():
        raise ValueError("wrong submission or host validation path")
    args.policy = "live" if args.execute else "scripted"
    args.version = f"v{args.version}"
    summary = dict(archive=stamp, mode=args.policy, starter_checked=bool(args.starter),
                   starter_validation=c_candidate_score(initial.parent, val), arms={})
    (args.output/"starter.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    arms = COLD
    if args.execute:
        weights = json.loads(args.weights.read_bytes())
        uri = weights["uri"]
        if (not uri.startswith(f"trio://{weights['run']}/sampler_weights/")
                or not any(c["path"] == uri and c["checkpoint_type"] == "sampler"
                           for c in weights["checkpoints"]["checkpoints"])):
            raise ValueError("expected a persistent sampler")
        summary.update(sampler_sha256=sha256(uri.encode()).hexdigest())
        arms = ("native", "brief") if args.brief else ("native",)
    first_prompt = None
    with service(args) as proc:
        for arm in arms:
            work = tmp/arm
            work.mkdir()
            host = LocalRun(work, "C", args.version, initial, train, val)
            results = []
            for step in (1, 2):
                responses = []

                def choose(frame):
                    native = frame["messages"]
                    menu = json.loads(native[-1]["content"])["choices"]
                    if not args.execute:
                        # Hold only on a singleton menu. On a real retry,
                        # choose the first remaining cold option in order.
                        if step == 1:
                            if arm not in menu:
                                raise ValueError("missing requested action")
                            return arm
                        return next(a for a in (*COLD, "hold") if a in menu)
                    sent = contextual(native) if arm == "brief" else native
                    print(json.dumps([sent]), file=proc.stdin, flush=True)
                    c = json.loads(proc.stdout.readline())
                    if (c["messages"] != sent or c["model"] != uri or c.get("replayed")
                            or not c["sampling_run"] or c["input"] <= 0):
                        raise ValueError("invalid live response")
                    responses.append(c)
                    append(args.output/"calls.jsonl", dict(c, arm=arm, round=step))
                    return c["raw"]

                parent = checkpoint_digest(host.parent)
                rec = host.step(choose)["configuration"]
                append(args.output/"rounds.jsonl", dict(rec, arm=arm))
                c, = rec["calls"]
                if (rec["policy"] != archive.stem or rec["parent_sha256"] != parent
                        or rec["train_sha256"] != report["train_sha256"]
                        or rec["validation_sha256"] != report["validation_sha256"]
                        or rec["round"] != step or not state_ok(rec)
                        or len(rec["results"]) > 1 or len(host.queries) != 1
                        or c["choice"] != rec["choice"] or rec["choice"] not in rec["allowed"]):
                    raise ValueError("inconsistent selection or unexpected data release")
                if args.execute:
                    response, = responses
                    if (c["raw"] != response["raw"][:600]
                            or c["observation"] != json.loads(response["messages"][-1]["content"])):
                        raise ValueError("selection and live response do not match")
                if step == 1:
                    first_prompt = first_prompt or c["input_sha256"]
                    if c["input_sha256"] != first_prompt:
                        raise ValueError("unpaired cold-start prompt")
                action, = [a for a, code in c["mapping"].items() if code == rec["choice"]]
                trial = rec["results"].get(rec["choice"], {})
                selected = checkpoint_digest(host.parent)
                if selected != (trial["sha256"] if rec["model_adopted"] else parent):
                    raise ValueError("selected checkpoint mismatch")
                measured = c_candidate_score(host.parent.parent, val)["rmse"]
                if rec["model_adopted"]:
                    expected = rec["host_metric"]
                elif results:
                    expected = results[-1]["selected_rmse"]
                else:
                    expected = summary["starter_validation"]["rmse"]
                if not math.isclose(measured, expected, rel_tol=1.e-10, abs_tol=1.e-10):
                    raise ValueError("selected model does not reproduce SDK validation")
                results.append(dict(round=step, action=action, choice=rec["choice"],
                                    retry=step == 2 and len(rec["allowed"]) > 1,
                                    trained=bool(rec["completed_trial_steps"]),
                                    adopted=rec["model_adopted"], fallback=rec["fallback_reason"],
                                    outcome=rec["outcome"], engine=trial.get("engine"),
                                    tokens=sum(r["input"]+r["output"] for r in responses),
                                    internal=trial.get("value"), host=rec.get("host_metric"),
                                    delta=rec.get("host_abs_delta"), selected_rmse=measured,
                                    selected=selected))
            summary["arms"][arm] = results
    summary["initial_prompt_sha256"] = first_prompt
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    for arm, rows in summary["arms"].items():
        print(arm, [(r["action"], r["outcome"], r["selected_rmse"]) for r in rows])
    if any(r["fallback"] or r["outcome"] == "host_veto"
           for rows in summary["arms"].values() for r in rows):
        raise ValueError("fallback or host veto, inspect the saved receipts")


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      BASELINE_CPU_THREADS="1")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--starter", type=Path, help="optional reference checkpoint to compare after fitting")
    for name in ("weights", "tokenizer", "python"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--execute", action="store_true", help="two paid calls per prompt setting")
    cli.add_argument("--brief", action="store_true", help="also run the extended prompt")
    cli.add_argument("--version", type=int, choices=(34, 35, 36), default=34)
    args = cli.parse_args()
    if args.version in (35, 36):
        COLD = ("lifetime", "flight") if args.version == 36 else ("lifetime", "scale")
    if args.execute and not (args.weights and args.tokenizer and args.python):
        cli.error("--execute needs --weights --tokenizer and --python")
    if args.brief and not args.execute:
        cli.error("--brief is only used for live evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as folder:
        run(args, Path(folder))
