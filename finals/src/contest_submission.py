"""One signal readout per round, with same-split and host acceptance gates."""

from functools import lru_cache
from pathlib import Path
import os
import hashlib
import tempfile
import math
import time

from baselines.model import Model, checkpoint_digest
from baselines.predict import predict as infer
import decision as d
from baselines.data import json_value, sha256, MAX_BYTES
import signals
import drift
import adaptation
import forward_gate
import selector as sel
import numpy as np


@lru_cache(maxsize=2)
def load(path):
    return Model.load(path)


@lru_cache(maxsize=2)
def _artifact(directory, name):
    # Check containment once per immutable checkpoint. Cache no query data.
    root = Path(directory).resolve()
    path = (root / name).resolve()
    path.relative_to(root)
    return load(path)


def predict(sample, model_dir):
    root = Path(model_dir).absolute()
    paths = (sample.context or {}).get("artifact", {}).get("checkpoint_paths")
    if not paths:
        paths = [str(p.relative_to(root)) for p in root.rglob("*.npz")]
    (name,) = [p for p in paths if p.endswith(".npz")]
    out = infer(_artifact(root, name), sample.inputs)["outputs"]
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
        self.transfer_data = drift.splits(self.parent, data, self.state)
        return self.transfer_data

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
        cached = self.cached_measurement(data)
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
            added = cached.get("new_train", 0) if cached else int(train["new"].sum())
            self.report.update(new_train=added, new_validation=parent_score.get("fresh_n", 0))
            opts, obs = drift.menu(self.meta, self.report["train_sha256"], parent_score,
                                   self.recent, self.rnd.round_index, added)
            if self.meta["profile"] == "C" and any(opts.values()):
                import fleet
                if train is not None:
                    obs["fleet"] = fleet.evidence(self.parent, train)
                elif "fleet" in cached.get("evidence", {}):
                    obs["fleet"] = cached["evidence"]["fleet"]
                if "fleet" in obs:
                    self.evidence = {"fleet": obs["fleet"]}
            if obs.get("failed"):
                for prior in reversed(self.history):
                    config = prior.get("configuration") or {}
                    if (config.get("choice") in obs["failed"] and config.get("parent_sha256") == self.checkpoint
                            and config.get("train_sha256") == self.report["train_sha256"]
                            and config.get("validation_sha256") == self.report["validation_sha256"]):
                        trial = config.get("results", {}).get(config["choice"], {}).get("val", {})
                        delta = drift.retry_delta(parent_score, trial)
                        if delta is not None:
                            obs["rejected_delta"] = delta
                            break
            if added and cached and any(opts.values()):
                obs.update(cached.get("evidence", {}))
            if added and train is not None and train["projected"] and any(opts.values()):
                stats = adaptation.summary(self.meta["signal_v5"], train)
                obs["train_error"] = [stats["residual"], stats["over"]]
                if self.meta["profile"] == "C":
                    obs["cohort"] = adaptation.describe(stats)
                    obs["parent_error"] = list(adaptation.current_error(self.meta["signal_v5"], train))
                estimate = forward_gate.forecast(self.meta["profile"], self.meta["signal_v5"], train)
                obs["outlook"] = round(estimate["forward"], 2)
                if (self.meta["profile"] == "C" and estimate["n"] >= 4 and
                        estimate["residual"] > 0 > estimate["stress"] and
                        0 < estimate["over"] < 1 and stats["spread"] > .015):
                    obs["reversal"] = round(estimate["stress"], 2)
            if added and any(opts.values()):
                self.evidence = {k: sel.small(obs[k]) for k in ("train_error", "cohort", "parent_error", "outlook", "reversal", "fleet") if k in obs}
        # A deliberate no-op applies only to this exact parent and these two files.
        retained = bool(cached and cached.get("voluntary_hold"))
        if retained:
            self.report["retained_decision"] = True
        if retained or (self.metric == "macro_f1" and self.before == 1.0):
            opts = {"A8": None}
        if any(opts.values()):
            opts["A8"] = None
            obs.update(choices=opts, voluntary=True)
        if list(opts) == ["A8"]:
            obs = dict(task=obs["task"], signal="hold", round=obs["round"],
                       val=round(self.before, 5), choices=opts)
        obs = sel.small(dict(obs, compact=True, word=True, route=True, robust=True))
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
            active_decision=len(opts) > 1 and not why,
            train_requested=opts[choice] is not None,
        )
        self.hypothesis = f"检验 {choice} 对 {self.metric} 的影响，只有严格改善才晋升"
        if self.report.get("new_train"):
            self.hypothesis = f"检验 {choice} 能否改善新增数据并控制总体和最差分组误差"
        if why and opts[choice] is not None:
            self.report["rule_fallback"] = choice
            self.hypothesis = f"模型输出无效，按预设候选 {choice} 训练并验收"
        if self.near_deadline():
            self.report["fallback_reason"] = "time_reserve"
            return self.finish("budget_hold", "预算不足以安全完成训练，保留父件")
        if opts[choice] is None:
            if why:
                return self.finish("invalid_hold", "模型输出无效，保留父模型")
            if len(opts) > 1:
                self.report["voluntary_hold"] = True
                self.hypothesis = "模型主动保留父模型，本批次不拟合候选"
                return self.finish("active_hold", self.hypothesis)
            return self.finish("hold", "沿用本批主动保留决策" if retained else "没有新的可执行候选")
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
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                child = signals.fit(self.parent, train, opts[key])
                self.child = child
                update = train.get("projected", False)
                if update:
                    measured, review = drift.select_update(self.meta["profile"], self.parent, child,
                                                          train, parent_score, val)
                else:
                    measured = signals.measure(child, val)
                value = measured[self.metric]
                thermal = not update and self.meta["profile"] == "C"
                gradients = child.meta["steps"] - self.meta["steps"] if thermal else 0
                kind = "thermal_solve_and_mlp" if thermal else "linear_solve"
                result = dict(spec=opts[key], steps=2 + gradients if thermal else (
                                  2 if not update and "forward_half" in child.meta["signal_v5"] else 1),
                              update_kind="median_residual" if update else kind, value=value, val=measured,
                              source=self.calls[0]["call_id"] if not why else "fallback",
                              gain=self.gain(value))
                if update:
                    result["update_kind"] = opts[key].get("method", "anchored_shift")
                    if measured.get("bearing_forecast"):
                        result["update_kind"] = "bearing_forecast"
                    if measured.get("cohort_forecast"):
                        result["update_kind"] = "cohort_forecast"
                        if "downstream" in child.meta["signal_v5"]["bank"][-1]:
                            result["update_kind"] = "directional_forecast"
                    if self.meta["profile"] == "C":
                        head = child.meta["signal_v5"]
                        local = (head.get("bank") or [{}])[-1]
                        if "scale_readout" in head or "scale_rejected" in review:
                            result["steps"] += 1
                        if "scale_readout" in head:
                            result["scale_readout"] = head["scale_readout"]
                            if not head.get("bank"):
                                result["update_kind"] = "life_scale"
                        if "alignment" in child.meta["signal_v5"]:
                            result["alignment"] = child.meta["signal_v5"]["alignment"]
                        if local.get("mode") == "aligned":
                            result.update(update_kind="aligned", correction=local.copy(),
                                          horizon=child.meta["signal_v5"].get("outlook"))
                        elif local.get("mode") == "window":
                            result.update(update_kind="window", correction=local.copy())
                            if "velocity" in child.meta["signal_v5"]:
                                result["velocity"] = child.meta["signal_v5"]["velocity"]
                            if "glide" in child.meta["signal_v5"]:
                                result["glide"] = child.meta["signal_v5"]["glide"]
                            if child.meta["signal_v5"].get("bridge"):
                                result["bridge"] = child.meta["signal_v5"]["bridge"]
                                result["steps"] += 1
                        elif "mode" in local:
                            result.update(update_kind=local["mode"],
                                          correction={k: local[k] for k in
                                                      ("current_error", "current_over", "signed",
                                                       "fade", "history")})
                        elif "signed" in local:
                            result.update(update_kind="signed_forecast",
                                          correction={k: local[k] for k in
                                                      ("current_error", "current_over", "signed",
                                                       "fade", "target", "mix_residual")})
                if thermal and "inverse_c" in child.meta["signal_v5"]:
                    # One condition solve plus one precision solve per RUL support value.
                    result["inverse_steps"] = 1 + int(np.unique(train["y"]).size)
                    result["steps"] += result["inverse_steps"] + 1  # support SVD
                    result["update_kind"] = "thermal_gas_consensus"
                    if child.meta["signal_v5"].get("cohort"):
                        result["steps"] += 1
                        result["health_residual"] = True
                    fleet_head = child.meta["signal_v5"].get("fleet")
                    if fleet_head:
                        result.update(cold_start=fleet_head["mode"], curves=len(fleet_head["lines"]),
                                      temporal_gate=True)
                        result["steps"] += len(fleet_head["lines"]) + 1
                        if fleet_head.get("curves"):
                            result["trajectory_count"] = len(fleet_head["curves"]["maps"])
                            result["steps"] += result["trajectory_count"] + 1
                    if child.meta["signal_v5"].get("guard"):
                        result["cold_start"] = "bounded_gas_contrast"
                        result["steps"] += 1  # joint conditional projection
                    transfer = child.meta["signal_v5"].get("transfer_bias")
                    if transfer:
                        result.update(update_kind="thermal_gas_transfer", folds=transfer["folds"])
                        result["steps"] += transfer["folds"]+1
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
        if update:
            result["review"] = review
            if not review["validation"]:
                return self.finish("drift_hold", "新增、历史或分组验证未通过")
            if not review["passed"]:
                reason = "长期校准未改善" if review.get("reason") == "alignment" else "候选在寿命继续下降的压力测试中扩大偏差"
                return self.finish("forward_hold", reason)
        if update and result["gain"] <= 0:
            self.report["recent_recovery"] = True
        if not update and not signals.guard(parent_score, measured):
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
                    if "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() != doc[key]:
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
        if "review" in result and (value is None or not math.isclose(
                value, result["value"], rel_tol=1e-5, abs_tol=1e-5)):
            return self.finish("host_veto", "增量候选总误差未通过平台复核")
        if not self.report.get("recent_recovery") and value is not None and self.sign * (value - self.before) <= 0:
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
        if outcome == "active_hold" or (outcome == "hold" and self.report.get("retained_decision")):
            receipt["voluntary_hold"] = True
        if key == "P" and getattr(self, "evidence", None):
            receipt["evidence"] = self.evidence
        receipt["sizes"] = dict(train=Path(self.rnd.data.train_path).stat().st_size,
                                val=Path(self.rnd.data.validation_path).stat().st_size)
        (self.state / "measured.json").write_text(d.encode(receipt), encoding="utf-8")
        self.report["projection_bytes"] = sum(f.stat().st_size for f in self.state.glob("*-projection.npz"))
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
