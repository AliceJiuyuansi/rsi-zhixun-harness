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
            return self.data_hold("contract_mismatch")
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
            seconds = max(0, int(self.deadline - time.monotonic())) if math.isfinite(self.deadline) else None
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                obs = r.observe(
                    self.parent,
                    train,
                    val,
                    history,
                    self.rnd.round_index,
                    self.rnd.frame.get("rounds_per_dataset", 10),
                    seconds,
                )
                d.encode(obs)
        except (ValueError, OSError, ArithmeticError, np.linalg.LinAlgError) as exc:
            return self.data_hold(type(exc).__name__)
        self.before = obs["performance"]["val"][self.metric]
        base = obs["baseline"]
        answer = d.ask(self.rnd, obs, self.calls)
        z = answer["z"]
        strength = r.strength(z, history)
        config = r.decode(base, z, strength)
        self.report.update(
            before=self.before,
            mode=answer["mode"],
            z=z,
            strength=strength,
            fallback="error" in self.calls[0],
            baseline=base,
            decoded=config,
        )
        self.hypothesis = f"同父对照，检验 {answer['mode']} z={z} 强度 {strength} 对 {self.metric} 的影响"
        if self.near_deadline():
            return self.finish("budget_hold", "剩余时间不足，保留父模型")
        if answer["mode"] == "hold":
            return self.finish("hold", "模型指示停止，本轮不续训")
        models = {}
        for key, spec in [("B", base), ("R", config)]:
            if key == "R" and (config == base or self.near_deadline() or "B" not in models):
                break
            source = self.calls[0]["call_id"] if key == "R" else "rule"
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    model, result = r.trial(self.parent, train, val, spec, self.near_deadline)
                    result.update(
                        source=source,
                        gain=r.gain(self.metric, result["value"], self.before),
                        val=evidence.score(model, val),
                    )
                    d.encode(result)
                models[key] = model
                self.results[key] = result
            except (ArithmeticError, ValueError, OSError) as exc:
                self.results[key] = dict(error=type(exc).__name__, spec=spec, source=source)
        if "R" in models:
            self.report["gain_vs_baseline"] = r.gain(
                self.metric, self.results["R"]["value"], self.results["B"]["value"]
            )
        if self.near_deadline():
            return self.finish("budget_hold", "训练用时达到保护线，保留父模型")
        if not models:
            return self.finish("training_hold", "没有可用候选，保留父模型")
        key = max(models, key=lambda k: self.sign * self.results[k]["value"])
        if self.results[key]["gain"] <= 0:
            return self.finish("hold", "同一验证集上无严格改善，保留父模型")
        try:
            folder = self.root / key
            folder.mkdir()
            path = folder / "checkpoint.npz"
            models[key].save(path)
            self.results[key]["sha256"] = checkpoint_digest(path)
        except (ValueError, OSError) as exc:
            return self.finish("training_hold", "候选保存失败 " + type(exc).__name__)
        return self.submit(key)

    def data_hold(self, error):
        self.report["data_error"] = error
        d.ask(self.rnd, dict(task=self.rnd.dataset_key, error=error, allowed="hold"), self.calls)
        self.calls[-1]["advisory_only"] = True
        return self.finish("data_hold", "输入校验失败，禁止训练，保留父模型")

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
            residual_adopted=key == "R",
        )
        change = f"同父实验 {len(self.results)} 个，保留父模型"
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
