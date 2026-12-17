"""Residual protocol, model receipts and bounded, versioned memory."""

import hashlib
import json
from baselines.data import json_value
from residual import valid, ZERO

VERSION = "lora_ver1"
SYSTEM = (
    "你是工业模型续训控制器。A最大化Macro-F1，B/C最小化RMSE。gap正表示验证较差。"
    "history的gain_vs_parent是提案相对父件，gain_vs_baseline是相对同父规则分支，正为改善，null为未测。"
    "dynamics和梯度变化来自上次尝试，未必采纳。输出单个JSON，不要解释。"
    "z依次为学习率、遍数、正则化、少数类或短寿命及高估样本重采样、稳定性(增强则降学习率和裁剪阈值)、隐藏层学习率。"
    "正数加强，负数减弱。6个整数各在[-2,2]，至多两个非零。"
    '有证据才修正，例如{"mode":"adjust","z":[-1,0,1,0,0,0]}。'
    '证据不足用{"mode":"keep_base","z":[0,0,0,0,0,0]}。'
    '确需停止用{"mode":"hold","z":[0,0,0,0,0,0]}。仅同验证集严格改善才可晋升，平分优先规则。'
)


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def compact(x):
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if isinstance(x, list):
        return [compact(v) for v in x]
    return x


def messages(observation):
    return [dict(role="system", content=SYSTEM), dict(role="user", content=encode(compact(observation)))]


def parse(raw):
    if not isinstance(raw, str) or len(raw) > 512:
        raise ValueError("length")
    doc = json_value(raw)
    if type(doc) is not dict or set(doc) != {"mode", "z"} or not valid(doc["z"]):
        raise ValueError("schema")
    if doc["mode"] not in (("adjust",) if any(doc["z"]) else ("keep_base", "hold")):
        raise ValueError("mode")
    return doc


def ask(rnd, obs, calls):
    msg = messages(obs)
    reply = rnd.model(msg, max_tokens=min(128, rnd.max_output_tokens), temperature=0, enable_thinking=False)
    raw = reply.text
    receipt = dict(
        call_id=reply.call_id,
        observation=compact(obs),
        input_sha256=hashlib.sha256(encode(msg).encode()).hexdigest(),
        response_sha256=hashlib.sha256(str(raw).encode(errors="replace")).hexdigest(),
    )
    calls.append(receipt)
    usage = reply.response.get("usage")
    if isinstance(usage, dict):
        receipt["tokens"] = {
            k: v
            for k, v in usage.items()
            if k in ("prompt_tokens", "completion_tokens", "total_tokens") and type(v) is int
        }
    try:
        receipt["decision"] = parse(raw)
        return receipt["decision"]
    except (ValueError, RecursionError, OverflowError):
        receipt["error"] = "invalid_residual"
        return dict(mode="keep_base", z=ZERO.copy())


def experience(report):
    tested = report["results"].get("R", report["results"].get("B", {}))
    return compact(
        dict(
            round=report["round"],
            parent=report["parent_sha256"],
            train=report.get("train_sha256"),
            projection=report.get("validation_sha256"),
            outcome=report["outcome"],
            selected=report["selected"],
            accepted=report["selected"] == ("R" if "R" in report["results"] else "B"),
            z=report.get("z"),
            strength=report.get("strength"),
            mode=report.get("mode"),
            gain_vs_parent=tested.get("gain"),
            gain_vs_baseline=report.get("gain_vs_baseline"),
            dynamics=tested.get("dynamics"),
            updates=tested.get("updates", {}),
            cost_seconds=report["cost_seconds"],
        )
    )


def remember(rnd, root, history):
    state = rnd.state_workspace(root / "state")
    path = state / "policy.json"
    by_round = {}
    if path.is_file() and path.stat().st_size <= 32768:
        try:
            doc = json_value(path.read_bytes())
            if doc["policy"] == VERSION and doc["dataset"] == rnd.dataset_key:
                for row in doc["recent"]:
                    if (
                        type(row["round"]) is int
                        and 0 < row["round"] < rnd.round_index
                        and isinstance(row.get("updates"), dict)
                        and type(row["parent"]) is str
                        and (row.get("z") is None or valid(row["z"]))
                        and len(encode(row)) < 2200
                    ):
                        by_round[row["round"]] = row
        except (TypeError, ValueError, KeyError, AttributeError, RecursionError, OSError):
            by_round.clear()
    for entry in history[-9:]:
        cfg = entry.get("configuration")
        if isinstance(cfg, dict) and cfg.get("policy") == VERSION and cfg.get("dataset") == rnd.dataset_key:
            try:
                if type(cfg["round"]) is int and 0 < cfg["round"] < rnd.round_index:
                    by_round[cfg["round"]] = experience(cfg)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
    return state, [by_round[i] for i in sorted(by_round)[-9:]]


def save(rnd, state, recent, report):
    memory = dict(policy=VERSION, dataset=rnd.dataset_key, recent=recent[-9:] + [experience(report)])
    try:
        (state / "policy.json").write_text(encode(memory), encoding="utf-8")
        size = sum(p.stat().st_size for p in state.rglob("*") if p.is_file())
    except OSError:
        return False
    if size <= min(rnd.limits.get(k, 512 * 1024**2) for k in ("state_bytes", "state_upload_bytes_per_round")):
        rnd.save_state(state)
        return True
    return False
