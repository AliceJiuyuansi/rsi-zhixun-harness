"""Gated residual workspace v2 training and inference."""

from functools import lru_cache
from pathlib import Path
import os
import tempfile
import math
import time

from baselines.model import Model, checkpoint_digest
from baselines.predict import predict as infer
import decision as d
import evidence
import residual as r
import selector as sel
import choices
import numpy as np


@lru_cache(maxsize=2)
def load(path):
    return Model.load(path)


def predict(sample, model_dir):
    root = Path(model_dir).resolve()
    paths = (sample.context or {}).get("artifact", {}).get("checkpoint_paths")
    if not paths:
        paths = [str(p.relative_to(root)) for p in root.rglob("*.npz")]
    (name,) = [p for p in paths if p.endswith(".npz")]
    path = (root / name).resolve()
    path.relative_to(root)
    out = infer(load(path), sample.inputs)["outputs"]
    if sample.task == "classification":
        # Match NumPy's first argmax when probabilities are exactly tied.
        winner = max(out, key=lambda item: item["score"])
        for item in out:
            if item is not winner and item["score"] == winner["score"]:
                item["score"] = math.nextafter(item["score"], 0.0)
    return out


MODE = "reuse"


class Session:
    def __init__(self, rnd, root):
        self.started = time.monotonic()
        self.deadline = self.started + (rnd.wall_seconds if rnd.wall_seconds is not None else math.inf)
        self.rnd = rnd
        self.root = root
        self.history = rnd.history()
        self.state, self.recent = d.remember(rnd, root, self.history)
        (name,) = [p for p in rnd.parent.descriptor["checkpoint_paths"] if p.endswith(".npz")]
        self.parent = Model.load(rnd.parent.path(name))
        self.meta = self.parent.meta
        self.metric = rnd.task.get("metric")
        self.sign = 1 if rnd.task.get("metric_direction") == "higher" else -1
        self.calls, self.results = [], {}
        self.report = dict(
            policy=d.VERSION,
            input_format="onsite-v4",
            dataset=rnd.dataset_key,
            round=rnd.round_index,
            model=rnd.model_name,
            parent_id=rnd.parent.artifact_id,
            parent_sha256=rnd.parent.checkpoint_sha256,
            metric=self.metric,
            calls=self.calls,
            results=self.results,
            selected="P",
        )
        self.selected_id = rnd.parent.artifact_id
        self.hypothesis = "保留当前父模型"

        self.report["gain_vs_baseline"] = None

    def near_deadline(self):
        return time.monotonic() + 2.0 >= self.deadline

    def run(self):
        contract = self.rnd.task
        expected = ("macro_f1", "higher") if self.meta["task"] == "classification" else ("rmse", "lower")
        if (
            contract.get("task") != self.meta["task"]
            or self.meta.get("profile") != self.rnd.dataset_key
            or (self.metric, contract.get("metric_direction")) != expected
        ):
            raise ValueError(f"task contract mismatch for {self.rnd.dataset_key}")
        try:
            train, val = evidence.load_splits(
                self.parent, self.rnd.data.train_path, self.rnd.data.validation_path
            )
            self.report.update(train_sha256=train["sha256"], validation_sha256=val["sha256"])
            history = [
                e
                for e in self.recent
                if e.get("train") == train["sha256"] and e.get("projection") == val["sha256"]
            ]
            seconds = (
                max(0, int(self.deadline - time.monotonic())) if math.isfinite(self.deadline) else None
            )
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                stalls = 0
                for entry in reversed(history):
                    if entry.get("accepted"):
                        break
                    stalls += 1
                opts = choices.menu(self.parent, len(train["y"]), stalls)
                obs = sel.state(
                    self.parent,
                    train,
                    val,
                    history,
                    self.rnd.round_index,
                    stalls,
                    opts,
                    seconds,
                    self.rnd.frame.get("rounds_per_dataset", 10),
                )
                d.encode(obs)
        except (ValueError, OSError, ArithmeticError, np.linalg.LinAlgError) as exc:
            # Never turn a schema/decoder failure into a successful zero-candidate round.
            stage = "observation" if "train_sha256" in self.report else "public split decoding"
            raise RuntimeError(f"{self.rnd.dataset_key} round {self.rnd.round_index}: {stage} failed ({type(exc).__name__})") from exc
        self.before = evidence.score(self.parent, val)[self.metric]
        if self.meta["profile"] == "A":
            import task_a
            opts, obs = task_a.configure(self.parent, train, opts, obs)
            if "pair_rule" not in obs and MODE in ("gated", "reuse"):
                obs = sel.narrow(obs)
        elif self.meta["profile"] == "C":
            import task_c
            opts, obs = task_c.configure(
                self.parent, train, opts, obs, self.recent, self.report["parent_sha256"]
            )
            self.report.update(c_policy=obs["c_policy"], allowed=list(obs["choices"]))
        elif MODE in ("gated", "reuse"):
            obs = sel.narrow(obs)
        self.report["mode"] = MODE
        choice, why = sel.choose(self.rnd, obs, self.calls)
        self.report.update(
            before=self.before,
            choice=choice,
            baseline=opts["A0"],
            fallback_reason=why,
            gain_vs_fixed=None,
            gain_vs_rule=None,
            gain_vs_base_qwen=None,
            gain_vs_official_pi=None,
            val_n=len(val["y"]),
            proposed=self.calls[0]["raw"],
            intervention=choice != "A0" and not why,
        )
        self.hypothesis = f"检验 {choice} 对 {self.metric} 的影响，只有严格改善才晋升"
        if self.near_deadline():
            self.report["fallback_reason"] = "time_reserve"
            return self.finish("budget_hold", "预算不足以安全完成训练，保留父件")
        if opts[choice] is None:
            return self.finish("hold", "模型选择跳过续训")
        key = choice
        if MODE == "reuse":
            source = self.previous_rejection(key, opts[key])
            if source is not None:
                self.report.update(reused_rejection_round=source, intervention=False, gain_vs_parent=None)
                return self.finish(
                    "duplicate_hold", f"第 {source} 轮相同父件、数据和参数已实测未改善，跳过重复训练"
                )
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                trial = task_c.trial if self.meta["profile"] == "C" else r.trial
                child, result = trial(self.parent, train, val, opts[key], self.near_deadline)
                result.update(
                    source=self.calls[0]["call_id"] if not why else "fallback",
                    gain=r.gain(self.metric, result["value"], self.before),
                    val=evidence.score(child, val),
                )
                d.encode(result)
            self.results[key] = result
            self.report["gain_vs_parent"] = result["gain"]
        except TimeoutError:
            return self.finish("budget_hold", "训练时间不足，撤销未完成候选")
        except (ArithmeticError, ValueError, OSError) as exc:
            self.results[key] = dict(error=type(exc).__name__, spec=opts[key])
            return self.finish("training_hold", "候选训练失败，保留父件")
        if result["gain"] <= 0:
            return self.finish("hold", "候选未超过同验证集父件")
        if self.near_deadline():
            return self.finish("budget_hold", "上传余量不足")
        try:
            folder = self.root / key
            folder.mkdir()
            path = folder / "checkpoint.npz"
            child.save(path)
            result["sha256"] = checkpoint_digest(path)
        except (ValueError, OSError) as exc:
            return self.finish("training_hold", "候选保存失败 " + type(exc).__name__)
        return self.submit(key)

    def previous_rejection(self, key, spec):
        # Compare the full native report, never its rounded prompt or compact state.
        fingerprint = (
            "policy",
            "mode",
            "dataset",
            "parent_sha256",
            "train_sha256",
            "validation_sha256",
            "before",
        )
        for item in reversed(self.history[-9:]):
            old = item.get("configuration")
            if not isinstance(old, dict) or any(old.get(k) != self.report[k] for k in fingerprint):
                continue
            if old.get("outcome") != "hold" or old.get("selected") != "P" or old.get("choice") != key:
                continue
            records = old.get("results")
            trial = records.get(key) if isinstance(records, dict) else None
            if not isinstance(trial, dict) or trial.get("spec") != spec:
                continue
            n = old.get("round")
            value = trial.get("value")
            if (
                type(n) is int
                and 0 < n < self.rnd.round_index
                and type(value) in (int, float)
                and math.isfinite(value)
                and type(trial.get("steps")) is int
                and trial["steps"] > 0
                and r.gain(self.metric, value, self.before) <= 0
            ):
                return n
        return None

    def submit(self, key):
        result = self.results[key]
        limit = min(
            self.rnd.limits.get(k, 512 * 1024**2)
            for k in ("artifact_bytes", "candidate_upload_bytes_per_round")
        )
        if (self.root / key / "checkpoint.npz").stat().st_size > limit:
            return self.finish("budget_hold", "候选超出上传预算，保留父模型")
        submitted = self.rnd.submit_candidate(
            self.root / key,
            checkpoint_paths=["checkpoint.npz"],
            code_paths=[],
            predict_argv=["python3", "/app/harness.py", "predict"],
            hypothesis=self.hypothesis,
            change_summary=f"{key} {d.encode(result['spec'])}",
            seed=self.meta["seed"],
            configuration=dict(
                policy=d.VERSION,
                trial=key,
                spec=result["spec"],
                proposed_by=result["source"],
                decision_call=self.calls[0]["call_id"],
                selected_by="validation_gate",
            ),
        )
        self.report["candidate_id"] = submitted["artifact_id"]
        summary = submitted.get("summary")
        if summary is None:
            summary = {}
        metrics = summary.get("metrics", summary) if isinstance(summary, dict) else None
        if not isinstance(metrics, dict):
            return self.finish("host_veto", "无法解析平台验证摘要")
        value = metrics.get(self.metric)
        if self.metric in metrics and (
            type(value) not in (int, float) or not 0 <= value < math.inf or (self.sign > 0 and value > 1)
        ):
            return self.finish("host_veto", "平台主指标无效")
        self.report["host_metric"] = value
        if value is not None and self.sign * (value - self.before) <= 0:
            return self.finish("host_veto", "平台回执未证实提升，保留父模型")
        self.report["selected"] = key
        self.selected_id = submitted["artifact_id"]
        measured = value if value is not None else result["val"][self.metric]
        source = "平台回执" if value is not None else "本地公开验证"
        self.finish(
            "adopt",
            f"验收采用 {key}。{source} {self.metric}，父模型 {self.before:.8g}，候选 {measured:.8g}。",
        )

    def finish(self, outcome, reason):
        key = self.report["selected"]
        self.report.update(outcome=outcome, selected_id=self.selected_id)

        self.report.update(
            cost_seconds=time.monotonic() - self.started,
            selected_by="validation_gate" if key != "P" else outcome,
            model_adopted=key != "P" and not self.report.get("fallback_reason"),
        )
        attempted_steps = sum(int(item.get("steps", 0)) for item in self.results.values())
        self.report["completed_trial_steps"] = attempted_steps
        change = f"{outcome}，已完成候选的更新步数 {attempted_steps}，保留父模型"
        if key != "P":
            change = f"采用 {key} {d.encode(self.results[key]['spec'])}"
        self.report["state_saved"] = not self.near_deadline() and d.save(
            self.rnd, self.state, self.recent, self.report
        )
        self.rnd.finish(
            selected_artifact_id=self.selected_id,
            reason=reason,
            hypothesis=self.hypothesis,
            change_summary=change,
            configuration=self.report,
            seed=self.meta["seed"],
            history_ids=[h["id"] for h in self.history],
            model_call_ids=list(self.rnd.call_ids),
        )


def train(rnd):
    with tempfile.TemporaryDirectory(dir=os.environ.get("CONTEST_WORK", "/workspace")) as tmp:
        Session(rnd, Path(tmp)).run()
