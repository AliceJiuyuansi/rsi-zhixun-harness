"""Shared, versioned online/offline candidate protocol. No post-action fields."""

import hashlib, json


SYSTEM = (
    '只输出一个JSON对象，例如{"choice":"A0"}。从给出的候选中只选一项，兼顾十轮最终表现、稳定性和成本。'
    "A最大化Macro-F1，B/C最小化RMSE。gap正表示验证较差。A0是固定残差，证据不足用A0。"
    "候选是相对A0的实际覆盖值，steps是预计最多更新步数。A8保留父模型。历史增益正为改善。"
)
IDS = ("A0", "A1", "A2", "A3", "A7", "A8")


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def small(x):
    if isinstance(x, float):
        return float(f"{x:.5g}")
    if isinstance(x, dict):
        return {k: small(v) for k, v in x.items()}
    if isinstance(x, list):
        return [small(v) for v in x]
    return x


def parse(raw, allowed):
    from baselines.data import json_value
    try:
        if not isinstance(raw, str) or len(raw) > 160:
            raise ValueError()
        obj = json_value(raw)
        if type(obj) != dict or set(obj) != {"choice"} or type(obj["choice"]) != str:
            raise ValueError()
        if obj["choice"] not in allowed:
            return "A0", "unknown_or_over_budget"
        return obj["choice"], None
    except (ValueError, TypeError, RecursionError):
        return "A0", "invalid_json_or_fields"


def state(m, t, v, h, i, stalls, opts=None, seconds=None, total=10):
    import choices as c
    import residual as r
    key = r.metric(m)
    score = r.score(m, v)
    tr = r.score(m, t)[key]
    task = m.meta["profile"]
    val = score[key]
    e = r.errors(m, v, t)
    if task == "A":
        by = score["by_label"]
        rec = [by[k]["recall"] for k in m.meta["classes"]]
        f = list(e["class_f1"].values())
        e.update(
            recall=rec,
            precision=[a * b / (2 * b - a) if b and 2 * b > a else 0 for a, b in zip(f, rec)],
            worst=min(e["class_f1"], key=e["class_f1"].get),
        )
    else:
        e.update(mae=score["mae"], bias=score["bias"], low_rul=score["low_rul"])
    dist = r.drift(t, v)
    prior = [x.get("metric") for x in h if x.get("metric") is not None] + [val]
    recent = [
        {
            k: x.get(k)
            for k in ("round", "choice", "metric", "gain_vs_parent", "steps", "accepted", "fallback")
        }
        for x in h[-2:]
    ]
    dyn = h[-1].get("dynamics") if h else None
    opts = c.menu(m, len(t["y"]), stalls) if opts is None else opts
    base = c.fixed(m, stalls)
    choices = {
        a: dict(
            steps=c.steps(m, len(t["y"]), opts[a]),
            change={k: v for k, v in (opts[a] or {}).items() if base[k] != v},
        )
        for a in IDS
        if a in opts
    }
    return small(
        dict(
            task=task,
            metric=key,
            round=i,
            left=total - i,
            remaining_s=seconds,
            stall=stalls,
            accepted=sum(bool(x.get("accepted")) for x in h),
            train=tr,
            val=val,
            best=(max if task == "A" else min)(prior),
            gap=tr - val if task == "A" else (val - tr) / max(tr, 1e-9),
            psi=[dist["psi_mean"], dist["psi_max"]],
            error=e,
            trend=None
            if not dyn
            else dict(
                slope=dyn["loss_slope"],
                loss=dyn["loss"][-3:],
                val=dyn["validation"][-3:],
                peak=dyn["best_epoch"],
                since=dyn["epochs_since_best"],
            ),
            history=recent,
            base=base,
            choices=choices,
        )
    )


def messages(obs, kind="compact"):
    if kind == "compact":
        obs = {k: v for k, v in obs.items() if k not in ("best", "remaining_s")}
        obs = dict(
            obs,
            error={
                k: v
                for k, v in obs["error"].items()
                if k
                in (
                    "worst",
                    "recall",
                    "confusion",
                    "rul_low_mid_high_rmse",
                    "over_ratio",
                    "bias",
                    "condition_00_rmse",
                )
            },
        )
        obs["history"] = [
            {k: v for k, v in x.items() if k not in ("round", "fallback", "metric")} for x in obs["history"]
        ]
    elif kind == "nohistory":
        obs = {k: v for k, v in obs.items() if k != "history"}
    elif kind == "small":
        obs = {k: v for k, v in obs.items() if k not in ("history", "error", "trend", "psi")}
    system = SYSTEM
    if "c_policy" in obs:
        system = (
            '只输出一个JSON对象，例如{"choice":"P8"}。仅从choices选一项，最小化发动机寿命RMSE。'
            'A0为残差，A7加强短寿命和高估样本，P8原始均匀采样，L1低学习率，D1侧重纠偏，A8跳过。'
            'recent仅用于判断策略趋势，gain正为当轮改善，bias正为高估。证据不足时用default。'
        )
    return [dict(role="system", content=system), dict(role="user", content=dump(obs))]


def narrow(obs):
    # Paired experiments support A2 for A/B or A7 for C; after a stall ask whether to stop.
    allowed = {"A0", "A8"} if obs["stall"] else {"A0", "A7" if obs["task"] == "C" else "A2"}
    return dict(obs, choices={k: v for k, v in obs["choices"].items() if k in allowed})


def names(obs):
    mapping = {"A8": "hold"}
    if obs["task"] == "B" and (obs.get("bearing") or "A4" in obs["choices"]):
        return dict(mapping, A2="track", A0="memory", A4="pace")
    if obs.get("typed") and obs["task"] == "C":
        extra = ({"A16": "clock", "A13": "flight", "A12": "scale", "A9": "health", "A10": "curve", "A11": "robust"} if obs["signal"] == "init"
                 else {"A9": "local", "A10": "balance", "A11": "pace", "A14": "arrival", "A15": "rate",
                       "A17": "atlas", "A18": "dynamic", "A19": "phase"})
        return dict(mapping, **extra, A1="lifetime" if obs["signal"] == "init" else "carry",
                    A3="pulse", A4="range", A5="pooled", A6="dynamic", A7="typed" if obs["signal"] == "init" else "joint",
                    A0="offset")
    if obs.get("clock") and obs["task"] == "C":
        return dict(mapping, A5="guarded", A7="population" if obs["signal"] == "init" else "joint",
                    A0="offset")
    if obs["task"] == "A":
        mapping.update(A0="balanced", A2="light", A7="regularized")
    elif obs["task"] == "B":
        mapping.update(dict(A0="spectral", A2="forward") if obs["signal"] == "init"
                       else dict(A0="shrink", A2="track"))
    else:
        mapping.update(dict(A0="thermal", A7="fusion", A4="consensus", A5="lower") if obs["signal"] == "init" or "A5" in obs["choices"] or "refit" in obs
                       else {k: v for k, v in (("A0", "shift"), ("A7", "envelope"),
                                                ("A2", "blend"), ("A3", "pace"), ("A4", "window"), ("A6", "glide")) if k in obs["choices"]})
    if obs.get("route") and mapping.get("A7") == "fusion":
        mapping.update(A4="hard", A5="cautious")
    return mapping


def parse_method(raw, mapping):
    # The short protocol accepts only exact menu entries. Older JSON
    # replies go through the same strict whitelist and duplicate-key checks.
    if isinstance(raw, str) and len(raw) <= 160 and raw.strip() in mapping:
        return raw.strip(), None
    return parse(raw, mapping)


def compact_policy(obs, methods):
    """Keep the action space, current evidence and retry deltas in a small request."""
    task, kind = obs["task"], obs["signal"]
    payload = dict(task=task, signal=kind)
    if kind == "hold":
        system = '只输出{"choice":"hold"}'
    else:
        system = '只输出{"choice":"候选名"}。'
        if kind == "update":
            system += "降低后续误差，风险高用hold。"
            methods = {k: (v["strength"] if v else None) for k, v in methods.items()}
            payload["n"] = obs.get("new", 0)
            if "train_error" in obs:
                evidence = obs.get("parent_error", obs["train_error"])
                payload["残差"] = [round(x, 2) for x in evidence]
            if "cohort" in obs:
                level, span, center, spread = obs["cohort"]
                payload["寿命"] = [round(level), round(span), round(center*1000), round(spread*1000)]
            if "outlook" in obs:
                payload["前推"] = round(obs["outlook"], 1)
            if "failed" in obs:
                payload["retry"] = obs.get("rejected_delta") or True
        else:
            system += "提高F1。" if task == "A" else "降低RMSE。"
            payload["val"] = round(obs["val"], 3)
            if task == "A":
                # A partial validation release can omit a class. Retain its
                # position and distinguish no support from zero correct predictions.
                payload["recall"] = [None if x is None else round(x, 2) for x in obs["recall"]]
            methods = {k: (next(iter(v.values())) if v else None) for k, v in methods.items()}
    payload["choices"] = methods
    if obs.get("word"):
        # The SDK still receives a real choice each round, including hold.
        if kind == "hold":
            payload = {"task": task, "choices": ["hold"]}
        else:
            payload["choices"] = list(methods)
            if "fleet" in obs:
                payload["fleet"] = obs["fleet"]
            if task == "A":
                payload["signal"] = "init"
        system = "只输出候选名" if kind != "update" else "降低后续误差。只输出候选名"
    return [dict(role="system", content=system), dict(role="user", content=dump(payload))]


def transfer_messages(obs):
    named = names(obs)
    methods = {named[k]: v for k, v in obs["choices"].items()}
    if "atlas" in obs:
        return [dict(role="user", content=dump(dict(task="C", choices=list(methods),
                                                   trajectory=obs["atlas"])))]
    if obs.get("lean") and obs["signal"] == "hold":
        if list(methods) != ["hold"]:
            raise ValueError("ambiguous hold request")
        return [dict(role="user", content=dump(dict(task=obs["task"], choices=["hold"])))]
    if obs.get("lean") and obs["task"] == "C" and obs.get("control"):
        from control_v35 import compact
        return [dict(role="user", content=dump(compact(obs, named, list(methods))))]
    if obs.get("clock") and obs["task"] == "C":
        body = dict(task="C", signal=obs["signal"], choices=list(methods))
        if obs.get("control"):
            # All features refer to the current parent or completed attempts.
            body.update(obs["control"])
            if obs.get("failed"):
                body["retry"] = [named.get(k, k) for k in obs["failed"]]
                if "rejected_delta" in obs:
                    body["fresh_history_pct"] = obs["rejected_delta"]
                if "reject" in obs:
                    body["reject"] = obs["reject"]
            body["reply"] = "只输出一个候选英文名"
            return [dict(role="user", content=dump(body))]
        if obs["signal"] != "hold":
            body["state"] = obs["fleet"]
            if obs["signal"] == "update" and len(obs["fleet"]) >= 12:
                # No use of future batches or validation answers.
                a = obs["fleet"]
                body["state"] = [round(float(v), 2) for v in a]
                body["regime"] = "resolved" if a[6] > 6 or a[7] > 4 else "limited"
                body["bias"] = "mixed" if .25 < a[10] < .75 else "under" if a[10] >= .75 else "over"
            if obs.get("failed"):
                body["retry"] = True
        body["reply"] = "只输出一个候选英文名"
        return [dict(role="user", content=dump(body))]
    if obs.get("route"):
        # The summary remains JSON for audit. A single user message avoids
        # repeating role and schema instructions on every inference.
        task, kind = obs["task"], obs["signal"]
        body = dict(task=task, choices=list(methods), rule="仅输出一个候选名" if kind != "hold" else "仅输出hold")
        if kind != "hold":
            update = kind == "update"
            body["signal"] = "update" if update else "init"
            if update:
                err = obs.get("parent_error") or obs["train_error"]
                body["x"] = [obs["new"], round(err[0], 1), round(10*err[1]),
                             round(obs["outlook"], 1)]
                if task == "B" and "bearing" in obs:
                    ref = obs["train_error"]
                    body["base"] = [round(ref[0], 1), round(10*ref[1])]
                    body["wear"] = obs["bearing"]
                if task == "C":
                    body["x"] += [round(v) for v in obs["cohort"][:2]]
                    body["x"] += [round(v) for v in obs.get("fleet", [])]
                if "failed" in obs:
                    body["retry"] = obs.get("rejected_delta") or True
            else:
                body["x"] = [round(obs["val"], 3)] + obs.get("fleet", [])
                if task == "A":
                    body["x"] += [None if a is None else round(a, 2) for a in obs["recall"]]
        if task == "B" and obs.get("lean") and kind != "hold":
            # Preserve the order and precision of all measurements. Store the
            # already-rounded deltas in tenths of a minute, also on retries.
            if update:
                body["batch"] = "retry" if obs.get("failed") else "new"
                for i in (1, 3):
                    body["x"][i] = round(10 * body["x"][i])
                if "base" in body:
                    body["base"][0] = round(10 * body["base"][0])
                    # bearing_v31.evidence already rounds these fields at source.
                    factors = (1, 1, 10, 100, 10, 100)
                    body["wear"] = [round(v*s) for v, s in zip(body["wear"], factors, strict=True)]
                    if body["base"] == body["x"][1:3]:
                        del body["base"]
            body.pop("rule")
            body["reply"] = "只输出候选名"
        elif obs.get("robust") and (task == "C" or (task == "B" and "retry" in body)) and kind != "hold":
            body.pop("rule")
            body["reply"] = "选一个候选英文名。只写名字，不要分析或解释。"
        return [dict(role="user", content=dump(body))]
    if obs.get("compact"):
        return compact_policy(obs, methods)
    if obs["signal"] == "hold":
        system = '无可训练项，只输出{"choice":"hold"}'
        payload = dict(task=obs["task"], signal="hold", choices=methods)
    elif obs["signal"] == "update" and obs["task"] in ("B", "C"):
        # The whitelist carries method names and strengths. Full precision
        # evidence is retained in the training data, not retransmitted on retry.
        guide = ("shift弱，envelope按寿命跨度及父模型残差校正。" if obs["task"] == "C" else
                 "shrink弱，track强。")
        if "pace" in methods or "blend" in methods:
            guide = "shift弱移，envelope局部上界，blend保留历史，pace按跨度前推。"
        system = '降RMSE。只输出{"choice":"候选名"}。' + guide
        payload = {k: obs[k] for k in ("task", "signal", "new", "recent") if k in obs}
        if "train_error" in obs:
            key = "参考真减估,高估率" if "parent_error" in obs else "真减估,高估率"
            payload[key] = [round(x, 2) for x in obs["train_error"]]
        if "parent_error" in obs:
            payload["父模型真减估,高估率"] = [round(x, 2) for x in obs["parent_error"]]
        if "cohort" in obs:
            level, span, center, spread = obs["cohort"]
            payload["估计,跨度,温差,MAD"] = [round(level, 1), round(span, 1),
                                                round(center, 3), round(spread, 3)]
        if "outlook" in obs:
            payload["前推真减估"] = obs["outlook"]
        if "reversal" in obs:
            payload["压力情景真减估"] = obs["reversal"]
        if "rejected_delta" in obs:
            payload["上个候选新旧误差变化%"] = obs["rejected_delta"]
        payload["choices"] = {k: v["strength"] if v else None for k, v in methods.items()}
    else:
        guide = {
            "A": "提高F1，阵列为各类召回率。ridge越小正则越弱。",
            "B": "降低跨工况RMSE。spectral频带回归，forward额外用训练集内部前向验证校正长期偏差。",
            "C": "降低RMSE。thermal双温度，fusion结合气路和父网络校正分歧。",
        }
        system = '只输出{"choice":"方法名"}，只从choices选一项。' + guide[obs["task"]]
        payload = dict(obs, choices=methods)
    if "failed" in obs:
        # Never include a rejected method name in the retry vocabulary.
        remaining = [k for k, v in methods.items() if v is not None]
        if "hold" in methods:
            system = ('上个方案未通过验收。仅从choices选择降低RMSE的候选或hold保留父模型。'
                      '只输出{"choice":"方法名"}。')
        payload["retry"] = True
    if obs.get("voluntary"):
        if "reversal" in obs:
            system += "工况分散，压力情景与本批偏差反向。优先考虑hold，若有充分依据也可更新。"
        elif obs["signal"] == "update":
            system += "看下一批。方向冲突或收益不足选hold保留父模型。"
        else:
            system += "无改善把握可选hold保留父模型。"
    return [dict(role="system", content=system), dict(role="user", content=dump(payload))]


def choose(rnd, obs, calls):
    import time

    msg = transfer_messages(obs) if "signal" in obs else messages(obs)
    short = obs.get("task") == "C" or (obs.get("task") == "B" and bool(obs.get("failed")))
    budget = 10 if obs.get("robust") and short else 40
    if obs.get("lean") and obs.get("signal") == "hold":
        budget = 2  # hold and EOS. Still issue a real, synchronous SDK call.
    limit = min(budget, rnd.max_output_tokens)
    start, cpu = time.monotonic(), time.process_time()
    reply = rnd.model(msg, max_tokens=limit, temperature=0, enable_thinking=False)
    elapsed, local = time.monotonic() - start, time.process_time() - cpu
    raw = reply.text
    mapping = {k: k for k in obs["choices"]}
    if "signal" in obs:
        named = names(obs)
        mapping = {named[k]: k for k in obs["choices"]}
    label, why = (parse_method if obs.get("word") else parse)(raw, mapping)
    choice = mapping[label] if not why else next(iter(obs["choices"]))
    if why and obs.get("voluntary") and "A8" in obs["choices"]:
        choice = "A8"
    if why and obs.get("robust") and obs.get("task") == "C" and "A7" in obs["choices"]:
        # An invalid message is never credited as a model decision. Fit only
        # the predeclared default and submit it to the same acceptance checks.
        choice = "A7"
    if why and "c_policy" in obs:
        choice = obs["c_policy"]["default"]
    usage = reply.response.get("usage") or {}
    calls.append(
        dict(
            call_id=reply.call_id,
            raw=raw[:600],
            choice=choice,
            fallback=why,
            mapping=mapping,
            observation=json.loads(msg[-1]["content"]),
            input_sha256=hashlib.sha256(dump(msg).encode()).hexdigest(),
            seconds=elapsed, cpu_seconds=local, max_tokens=limit,
            tokens={
                k: usage[k]
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                if isinstance(usage, dict) and type(usage.get(k)) == int
            },
        )
    )
    return choice, why
