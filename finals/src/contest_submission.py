"""One signal readout per round, with same-split and host acceptance gates."""

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
import os
import tempfile
import math
import time

from baselines.model import Model, checkpoint_digest
from baselines.predict import predict as infer
import decision as d
from baselines.data import json_value, MAX_BYTES
import signals
import drift
import selector as sel
import numpy as np


@lru_cache(maxsize=2)
def load(path):
    model = Model.load(path)
    head = model.meta.get("signal_v5", {})
    if model.meta.get("profile") == "B" and "transfer" in head:
        # Inference-only instance. Keep training and serialized metadata intact.
        for key in ("mean", "scale", "weights", "threshold"):
            head[key] = np.asarray(head[key])
    return model


def predict(sample, model_dir):
    root = Path(model_dir).resolve()
    paths = (sample.context or {}).get("artifact", {}).get("checkpoint_paths")
    if not paths:
        paths = [str(p.relative_to(root)) for p in root.rglob("*.npz")]
    (name,) = [p for p in paths if p.endswith(".npz")]
    path = root / name
    # A direct, non-symlink child of the resolved directory is canonical.
    if name != path.name or path.is_symlink():
        path = path.resolve()
    path.relative_to(root)
    out = infer(load(path), sample.inputs)["outputs"]
    if sample.task == "classification":
        # Match NumPy's first argmax when probabilities are exactly tied.
        winner = max(out, key=lambda item: item["score"])
        for item in out:
            if item is not winner and item["score"] == winner["score"]:
                item["score"] = math.nextafter(item["score"], 0.0)
    return out


MODE = "signal"


class Session:
    def __init__(self, rnd, root):
        self.started = time.monotonic()
        self.deadline = self.started + (rnd.wall_seconds if rnd.wall_seconds is not None else math.inf)
        self.rnd = rnd
        self.root = root
        self.history = rnd.history()
        self.state, self.recent = d.remember(rnd, root, self.history)
        (name,) = [p for p in rnd.parent.descriptor["checkpoint_paths"] if p.endswith(".npz")]
        path = rnd.parent.path(name)
        self.parent = Model.load(path)
        self.checkpoint = checkpoint_digest(path)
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

    def read_splits(self, data):
        if self.meta["profile"] == "A":
            return signals.splits(self.meta, data, self.state)
        self.transfer_data = drift.splits(self.parent, data, self.state,
                                          reset=self.report.get("projection_reset", False))
        train, val = self.transfer_data
        if self.meta["profile"] == "B" and train["projected"]:
            # Never train on an ambiguous delta or silently lose the fresh gate.
            if (not train.get("transition") or train["transition"] != val.get("transition")
                    or train["new"].any() != val["new"].any()):
                train["new"][:] = val["new"][:] = False
                self.report["projection_reset"] = True
        if self.meta["profile"] == "C" and train["projected"]:
            # The anchor alone cannot prove that both splits are current.
            previous = next((row for row in self.recent
                             if row["round"] == self.rnd.round_index - 1), {})
            aligned = (train["previous_digest"] and val["previous_digest"]
                       and train["previous_digest"] == previous.get("train")
                       and val["previous_digest"] == previous.get("projection")
                       and train["transition"] == val["transition"] in ("same", "append")
                       and train["new"].any() == val["new"].any())
            if not aligned:
                train["new"][:] = val["new"][:] = False
                self.report["projection_reset"] = True
        return self.transfer_data

    def previous_b(self):
        # The workspace can be several rounds old when an upload was skipped.
        # Only the host's immediately preceding record can attest to this pair.
        for item in reversed(self.history):
            cfg = item.get("configuration")
            if not isinstance(cfg, dict) or cfg.get("round") != self.rnd.round_index - 1:
                continue
            if (cfg.get("policy") == d.VERSION and cfg.get("dataset") == "B"
                    and cfg.get("selected_id") == self.selected_id and cfg.get("state_saved") is True
                    and isinstance(cfg.get("results"), dict) and isinstance(cfg.get("selected"), str)
                    and isinstance(cfg["results"].get(cfg["selected"], {}), dict)
                    and cfg.get("b_projection_sha256")
                    and cfg["b_projection_sha256"] == drift.projection_digest(self.state, cfg)):
                return cfg
            break
        self.report["projection_reset"] = True
        return None

    def run(self):
        contract = self.rnd.task
        expected = ("macro_f1", "higher") if self.meta["task"] == "classification" else ("rmse", "lower")
        if (
            contract.get("task") != self.meta["task"]
            or self.meta.get("profile") != self.rnd.dataset_key
            or (self.metric, contract.get("metric_direction")) != expected
        ):
            raise ValueError(f"task contract mismatch for {self.rnd.dataset_key}")
        data = self.rnd.data
        train = val = None
        projected_b = self.meta["profile"] == "B" and self.meta.get("signal_v5", {}).get("anchor")
        last = self.previous_b() if projected_b else None
        cached = None if self.report.get("projection_reset") else self.cached_measurement(data)
        if (cached and self.meta["profile"] == "C" and self.meta.get("signal_v5", {}).get("anchor")
                and not all((self.state / f"{name}-projection.npz").is_file() for name in ("train", "validation"))):
            # A cached A8 exits before read_splits. Rebuild both masks and remeasure together.
            self.report["projection_reset"] = True
            cached = None
        if cached and last:
            metrics = last["results"].get(last["selected"], {}).get("val", last.get("parent_metrics"))
            if (cached.get("new_train") != last.get("new_train") or cached["metrics"] != metrics
                    or cached["train"] != last["train_sha256"] or cached["val"] != last["validation_sha256"]
                    or cached["val_n"] != last.get("val_n")):
                cached = None
        if cached:
            parent_score, val_n = cached["metrics"], cached["val_n"]
            self.report.update(train_sha256=cached["train"], validation_sha256=cached["val"],
                               reused_measurement=True)
        else:
            train, val = self.read_splits(data)
            self.report.update(train_sha256=train["sha256"], validation_sha256=val["sha256"],
                               cache_hits=train["cache_hits"] + val["cache_hits"])
            parent_score = signals.measure(self.parent, val)
            val_n = len(val["y"])
        self.before = parent_score[self.metric]
        if self.meta["profile"] == "A":
            opts, obs = signals.menu(self.meta, self.report["train_sha256"], parent_score,
                                     self.recent, self.rnd.round_index)
        else:
            if cached:
                added = cached.get("new_train", 0)
            else:
                assert train is not None
                added = int(train["new"].sum())
            self.report.update(new_train=added, new_validation=parent_score.get("fresh_n", 0))
            opts, obs = drift.menu(self.meta, self.report["train_sha256"], parent_score,
                                   self.recent, self.rnd.round_index, added)
        if self.metric == "macro_f1" and self.before == 1.0:
            opts = {"A8": None}
        if list(opts) == ["A8"]:
            obs = dict(task=obs["task"], signal="hold", round=obs["round"],
                       val=round(self.before, 5), choices=opts)
        obs = sel.small(obs)
        self.report.update(allowed=list(opts), parent_metrics=parent_score, signal=obs["signal"])
        self.report["mode"] = MODE
        choice, why = sel.choose(self.rnd, obs, self.calls)
        self.report.update(
            before=self.before,
            choice=choice,
            baseline=signals.PLANS[self.meta["profile"]]["A0"],
            fallback_reason=why,
            gain_vs_fixed=None,
            gain_vs_rule=None,
            gain_vs_base_qwen=None,
            gain_vs_official_pi=None,
            val_n=val_n,
            proposed=self.calls[0]["raw"],
            intervention=opts[choice] is not None and not why,
        )
        self.hypothesis = f"检验 {choice} 对 {self.metric} 的影响，只有严格改善才晋升"
        if self.report.get("new_train"):
            self.hypothesis = f"检验 {choice} 能否改善新增数据并控制总体和最差分组误差"
        if self.near_deadline():
            self.report["fallback_reason"] = "time_reserve"
            return self.finish("budget_hold", "预算不足以安全完成训练，保留父件")
        if opts[choice] is None:
            return self.finish("hold", "模型选择跳过续训")
        key = choice
        if self.metric == "macro_f1" and self.before == 1.0:
            self.report["intervention"] = False
            return self.finish("ceiling_hold", "当前验证 Macro-F1 已达上限，保留父模型")
        if self.history:
            source = self.previous_rejection(key, opts[key])
            if source is not None:
                self.report.update(reused_rejection_round=source, intervention=False, gain_vs_parent=None)
                return self.finish(
                    "duplicate_hold", f"第 {source} 轮相同父件、数据和参数已实测未改善，跳过重复训练"
                )
        if train is None:
            train, val = self.read_splits(data)
            if (train["sha256"], val["sha256"]) != (self.report["train_sha256"], self.report["validation_sha256"]):
                raise ValueError("public splits changed during decision")
            self.report["cache_hits"] = train["cache_hits"] + val["cache_hits"]
            if self.report.get("projection_reset"):
                # The cached measurement may be valid even when a projection was lost.
                self.report.update(new_train=0, new_validation=0, intervention=False,
                                   parent_metrics=signals.measure(self.parent, val))
                return self.finish("hold", "跨轮投影缺失或过期，重建后等待新增样本")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                child = signals.fit(self.parent, train, opts[key])
                self.child = child
                measured = signals.measure(child, val)
                update = train.get("projected", False)
                value = measured[self.metric]
                thermal = not update and self.meta["profile"] == "C"
                gradients = child.meta["steps"] - self.meta["steps"] if thermal else 0
                kind = "thermal_solve_and_mlp" if thermal else "linear_solve"
                result: dict = dict(spec=opts[key], steps=2 + gradients if thermal else 1,
                              update_kind="median_residual" if update else kind, value=value, val=measured,
                              source=self.calls[0]["call_id"] if not why else "fallback",
                              gain=self.gain(value))
                d.encode(result)
            self.results[key] = result
            self.report["gain_vs_parent"] = result["gain"]
        except TimeoutError:
            return self.finish("budget_hold", "训练时间不足，撤销未完成候选")
        except (ArithmeticError, ValueError, OSError, np.linalg.LinAlgError) as exc:
            self.results[key] = dict(error=type(exc).__name__, spec=opts[key])
            return self.finish("training_hold", "候选训练失败，保留父件")
        if not update and result["gain"] <= 0:
            return self.finish("hold", "候选未超过同验证集父件")
        if update and not drift.gate(parent_score, measured):
            return self.finish("drift_hold", "新增或历史验证样本误差超限，保留父模型")
        if update and result["gain"] <= 0:
            self.report["recent_recovery"] = True
        if not signals.guard(parent_score, measured):
            return self.finish("worst_hold", "平均指标改善，但最差分组损失扩大，保留父模型")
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

    def cached_measurement(self, data):
        # A successful measurement belongs to this exact checkpoint and both public files.
        path = self.state / "measured.json"
        if not path.is_file() or path.stat().st_size > 8192:
            return None
        try:
            doc = json_value(path.read_bytes())
            if doc["checkpoint"] != self.checkpoint or doc["policy"] != d.VERSION:
                return None
            for key, src in (("train", data.train_path), ("val", data.validation_path)):
                src = Path(src)
                if src.is_symlink() or not src.is_file() or src.stat().st_size > MAX_BYTES:
                    return None
                if "sizes" in doc and doc["sizes"][key] != src.stat().st_size:
                    return None
                with src.open("rb") as stream:
                    digest = "sha256:" + file_digest(stream, "sha256").hexdigest()
                if digest != doc[key]:
                    return None
            if doc["val_n"] > 0 and math.isfinite(doc["metrics"][self.metric]):
                return doc
        except (KeyError, TypeError, ValueError, OSError):
            pass
        return None

    def gain(self, value):
        if self.sign == 1:
            return value - self.before
        return (self.before - value) / max(self.before, 1e-9)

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
                and self.gain(value) <= 0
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
        if self.report.get("recent_recovery"):
            if value is None or not math.isclose(value, result["value"], rel_tol=1e-5, abs_tol=1e-5):
                return self.finish("host_veto", "近期恢复方案的总误差未通过平台复核")
        elif value is not None and self.sign * (value - self.before) <= 0:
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
        selected = self.results.get(key, {})
        if hasattr(self, "transfer_data") and not self.near_deadline():
            drift.save_projection(self.child if key != "P" else self.parent, self.transfer_data)
        receipt = dict(policy=d.VERSION, new_train=self.report.get("new_train", 0), checkpoint=selected.get("sha256", self.checkpoint),
                       train=self.report["train_sha256"], val=self.report["validation_sha256"],
                       val_n=self.report["val_n"], metrics=selected.get("val", self.report["parent_metrics"]))
        receipt["sizes"] = dict(train=Path(self.rnd.data.train_path).stat().st_size,
                                val=Path(self.rnd.data.validation_path).stat().st_size)
        (self.state / "measured.json").write_text(d.encode(receipt), encoding="utf-8")
        self.report["projection_bytes"] = sum(f.stat().st_size for f in self.state.glob("*-projection.npz"))
        self.report["state_saved"] = not self.near_deadline() and d.save(
            self.rnd, self.state, self.recent, self.report
        )
        if self.meta["profile"] == "B" and self.report["state_saved"]:
            selected_model = self.child if key != "P" else self.parent
            if selected_model.meta.get("signal_v5", {}).get("anchor"):
                self.report["b_projection_sha256"] = drift.projection_digest(self.state, self.report)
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
