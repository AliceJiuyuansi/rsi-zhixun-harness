"""One signal readout per round, with same-split and host acceptance gates."""

from functools import lru_cache
from pathlib import Path
import os
import hashlib
import tempfile
import math
import time

import decision as d
import selector as sel
from idle_v36 import receipt as repeat_receipt


@lru_cache(maxsize=2)
def load(path):
    from baselines.model import Model
    return Model.load(path)


@lru_cache(maxsize=2)
def _artifact(directory, name):
    # Check containment once per immutable checkpoint. Cache no query data.
    root = Path(directory).resolve()
    path = (root / name).resolve()
    path.relative_to(root)
    return load(path)


def _checkpoint_paths(root):
    """Find flat SDK checkpoints without recursive traversal. Never cache a prediction."""
    with os.scandir(root) as files:
        names = []
        for f in files:
            if f.is_dir(follow_symlinks=False):
                return [str(p.relative_to(root)) for p in root.rglob("*.npz")]
            if f.name.endswith(".npz"):
                names.append(f.name)
    return names


def predict(sample, model_dir):
    from baselines.predict import predict as infer
    root = (model_dir if isinstance(model_dir, Path) and model_dir.is_absolute()
            else Path(model_dir).absolute())
    paths = (sample.context or {}).get("artifact", {}).get("checkpoint_paths")
    if not paths:
        paths = _checkpoint_paths(root)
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
        self.started, self.cpu = time.monotonic(), time.process_time()
        self.timing = {}
        self.deadline = self.started + (rnd.wall_seconds if rnd.wall_seconds is not None else math.inf)
        self.rnd = rnd
        self.root = root
        self.history = rnd.history()
        (name,) = [p for p in rnd.parent.descriptor["checkpoint_paths"] if p.endswith(".npz")]
        path = rnd.parent.path(name)
        self.repeat = repeat_receipt(rnd, Path(path), d.VERSION)
        if self.repeat:
            self.meta = self.repeat["repeat"]
            self.checkpoint = self.repeat["checkpoint"]
        else:
            from baselines.model import Model, checkpoint_digest
            self.state, self.recent = d.remember(rnd, root, self.history)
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

    def mark(self, name):
        wall, cpu = time.monotonic(), time.process_time()
        last_wall, last_cpu = getattr(self, "_tick", (self.started, self.cpu))
        self.timing[name] = [round(wall-last_wall, 6), round(cpu-last_cpu, 6)]
        self._tick = wall, cpu

    def near_deadline(self):
        return time.monotonic() + 2.0 >= self.deadline

    def read_splits(self, data):
        if self.meta["profile"] == "A":
            from a_fast import splits
            return splits(self.parent, data, self.state)
        import drift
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
        self.mark("open")
        if not self.repeat:
            import numpy as np
            import signals
            import drift
            from baselines.model import checkpoint_digest
        cached = self.repeat or self.cached_measurement(data)
        if not cached and self.meta["profile"] == "A":
            from a_fast import extend_ceiling
            cached = extend_ceiling(self.parent, data, self.state, self.checkpoint, self.report)
        if cached:
            if "appended_validation" in cached:
                self.report["appended_validation"] = cached["appended_validation"]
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
        if self.repeat:
            opts, obs = {"A8": None}, dict(task=self.meta["profile"], round=self.rnd.round_index)
            if self.meta["profile"] != "A":
                self.report.update(new_train=0, new_validation=0)
        elif self.meta["profile"] == "A":
            opts, obs = signals.menu(self.meta, self.report["train_sha256"], parent_score,
                                     self.recent, self.rnd.round_index)
        else:
            added = cached.get("new_train", 0) if cached else int(train["new"].sum())
            self.report.update(new_train=added, new_validation=parent_score.get("fresh_n", 0))
            opts, obs = drift.menu(self.meta, self.report["train_sha256"], parent_score,
                                   self.recent, self.rnd.round_index, added, control=38 if self.meta["profile"] == "C" else 36)
            if self.meta["profile"] == "C" and any(opts.values()):
                if train is not None:
                    import control_v35
                    obs["fleet"], obs["control"], check = control_v35.observe(self.parent, train, parent_score)
                    if check is not None:
                        self.report["cold_audit"] = check
                elif "fleet" in cached.get("evidence", {}):
                    obs.update(cached["evidence"])
                if "fleet" in obs:
                    self.evidence = {k: sel.small(obs[k]) for k in ("fleet", "control") if k in obs}
            if obs.get("failed"):
                for prior in reversed(self.history):
                    config = prior.get("configuration") or {}
                    if (config.get("choice") in obs["failed"] and config.get("parent_sha256") == self.checkpoint
                            and config.get("train_sha256") == self.report["train_sha256"]
                            and config.get("validation_sha256") == self.report["validation_sha256"]):
                        trial = config.get("results", {}).get(config["choice"], {}).get("val", {})
                        if self.meta["profile"] == "C":
                            import control_v34
                            prior_result = config.get("results", {}).get(config["choice"], {})
                            obs["reject"] = control_v34.rejection(prior_result, config.get("outcome"))
                        delta = drift.retry_delta(parent_score, trial)
                        if delta is not None:
                            obs["rejected_delta"] = delta
                            break
            if added and cached and any(opts.values()):
                obs.update(cached.get("evidence", {}))
            if self.meta["profile"] == "B" and added and train is not None and train["projected"] and any(opts.values()):
                from bearing_v31 import evidence
                obs.update(evidence(self.parent, train))
            if added and any(opts.values()):
                self.evidence = {k: sel.small(obs[k]) for k in ("train_error", "bearing", "cohort", "parent_error", "outlook", "reversal", "fleet", "control") if k in obs}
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
        if self.meta["profile"] == "C":
            obs.update(clock=True, typed=True)
        obs = sel.small(dict(obs, lean=True, compact=True, word=True, route=True, robust=True))
        if self.meta["profile"] == "C" and "A15" in opts and train is not None:
            import atlas_v52 as atlas
            h = self.parent.meta["signal_v5"]
            if atlas.eligible(h, train):
                x, y = atlas.batch(train)
                obs = atlas.observation(atlas.evidence(np.asarray(h["atlas52"]), x, y,
                                                      max(.001, h["noise"]), h["typical"]))
                opts = obs["choices"]
        self.report.update(allowed=list(opts), parent_metrics=parent_score, signal=obs["signal"])
        self.report["mode"] = MODE
        self.mark("measure")
        choice, why = sel.choose(self.rnd, obs, self.calls)
        self.mark("model")
        self.report.update(
            before=self.before,
            choice=choice,
            baseline=self.meta["baseline"] if self.repeat else signals.PLANS[self.meta["profile"]]["A0"],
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
                fit_train = train
                if self.meta["profile"] == "A":
                    self.report["fit_rows"] = len(train["y"])
                if self.meta["profile"] == "B":
                    if not train.get("projected"):
                        from b_sample_v37 import sample
                        fit_train = sample(train)
                        self.report["sampling"] = fit_train["sampling"]
                    self.report["fit_rows"] = (int(fit_train["new"].sum()) if fit_train.get("projected")
                                               else len(fit_train["y"]))
                child = signals.fit(self.parent, fit_train, opts[key])
                self.child = child
                update = train.get("projected", False)
                if update:
                    measured, review = drift.select_update(self.meta["profile"], self.parent, child,
                                                          train, parent_score, val)
                elif child.meta["signal_v5"].get("bearing"):
                    # At IMS startup the parent had no reusable projection.
                    # Use the child's exact validation projection for both
                    # the RMSE/quantile review and eventual state, once.
                    projected = dict(val, x=drift.project(child, val["x"], serving=True), projected=True)
                    measured = drift.measure(child, projected)
                    self.candidate_data = (train, projected)
                elif child.meta["signal_v5"].get("student"):
                    # Reuse the exact deployment projection only if this
                    # candidate is later adopted. A veto keeps parent data.
                    projected = dict(val, x=drift.project(child, val["x"], serving=True), projected=True)
                    from censor_v39 import select
                    measured = select(child, projected, parent_score)
                    self.candidate_data = (train, projected)
                else:
                    measured = signals.measure(child, val)
                value = measured[self.metric]
                result = dict(spec=opts[key],
                              steps=2 if not update and "forward_half" in child.meta["signal_v5"] else 1,
                              update_kind="median_residual" if update else "linear_solve",
                              value=value, val=measured,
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
                    h = child.meta["signal_v5"]
                    region = h.get("regional")
                    result.update(update_kind=h.get("method", "starter_prior"),
                                  healthy_mlp=h["healthy_mlp"], low_wear=bool(h.get("limit")),
                                  limit_only=bool(h.get("limit_only")),
                                  region=region[1:] if region else None,
                                  regional_gain=h.get("regional_gain"),
                                  clock=h.get("clock", h["typical"]), observations=h.get("seen", 0),
                                  profiles=len(h["profiles"]), split_types=bool(h.get("types")),
                                  lifetime=bool(h["spec"].get("lifetime")),
                                  transient=h.get("carry"), student=bool(h.get("student")),
                                  engine=("scale" if h.get("response38", {}).get("use_scale") else
                                          "clock" if "response38" in h else "flight" if "independent" in h else
                                          "scale" if "scale" in h else h["spec"].get("engine")),
                                  launch_selection=h.get("launch_selection"),
                                  provisional="posterior" not in h and bool(h.get("renewal")),
                                  renewal=h.get("renew_method"),
                                  steps=1 if update else 2+len(h["profiles"]))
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
                if self.meta["profile"] == "C":
                    reason = "设备更新未通过前向预测与跨工况验收"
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
        from baselines.data import json_value, MAX_BYTES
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
        self.mark("compute")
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
        self.mark("host")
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
        if self.meta["profile"] == "C" and value is not None:
            self.report["host_abs_delta"] = abs(value-result["value"])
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
        if self.repeat:
            self.report.update(state_reused=True, state_saved=False, projection_bytes=self.repeat["projection_bytes"])
        else:
            self.persist(key, outcome, selected)
        self.mark("finish_setup")
        self.report.update(phase_wall_cpu=self.timing, cpu_seconds=time.process_time()-self.cpu,
                           elapsed_before_finish=time.monotonic()-self.started)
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

    def persist(self, key, outcome, selected):
        if hasattr(self, "transfer_data") and not self.near_deadline():
            import drift
            if key == "P":
                drift.save_projection(self.parent, self.transfer_data)
            else:
                drift.save_projection(self.child, getattr(self, "candidate_data", self.transfer_data))
        receipt = dict(policy=d.VERSION, new_train=self.report.get("new_train", 0), checkpoint=selected.get("sha256", self.checkpoint),
                       train=self.report["train_sha256"], val=self.report["validation_sha256"],
                       val_n=self.report["val_n"], metrics=selected.get("val", self.report["parent_metrics"]))
        if outcome == "active_hold" or (outcome == "hold" and self.report.get("retained_decision")):
            receipt["voluntary_hold"] = True
        if key == "P" and getattr(self, "evidence", None):
            receipt["evidence"] = self.evidence
        receipt["sizes"] = dict(train=Path(self.rnd.data.train_path).stat().st_size,
                                val=Path(self.rnd.data.validation_path).stat().st_size)
        meta = (self.parent if key == "P" else self.child).meta
        trained = meta.get("signal_v5", {}).get("train")
        if (receipt.get("voluntary_hold") or (receipt["metrics"]["macro_f1"] == 1.
                if meta["profile"] == "A" else trained == receipt["train"])):
            receipt["repeat"] = dict(profile=meta["profile"], task=meta["task"], metric=self.metric,
                                     seed=meta["seed"], parent=self.selected_id, trained_on=trained,
                                     baseline=self.report["baseline"])
        self.report["projection_bytes"] = sum(f.stat().st_size for f in self.state.glob("*-projection.npz"))
        receipt["projection_bytes"] = self.report["projection_bytes"]
        (self.state / "measured.json").write_text(d.encode(receipt), encoding="utf-8")
        self.mark("prepare_state")
        self.report["state_saved"] = not self.near_deadline() and d.save(
            self.rnd, self.state, self.recent, self.report
        )


def train(rnd):
    with tempfile.TemporaryDirectory(dir=os.environ.get("CONTEST_WORK", "/workspace")) as tmp:
        Session(rnd, Path(tmp)).run()
