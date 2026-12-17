"""Residual protocol, model receipts and bounded, versioned memory."""

from baselines.data import json_value


VERSION = "lab60_guarded"
from selector import dump as encode, small as compact


def experience(report):
    result = next(iter(report["results"].values()), {})
    return compact(
        dict(
            round=report["round"],
            parent=report["parent_sha256"],
            train=report.get("train_sha256"),
            projection=report.get("validation_sha256"),
            choice=report.get("choice"),
            spec=result.get("spec"),
            gain_vs_parent=result.get("gain"),
            gain_vs_fixed=None,
            accepted=report["selected"] != "P",
            selected=report["selected"],
            metric=report.get("before") if report["selected"] == "P" else result.get("value"),
            bias=result.get("val", {}).get("bias"),
            steps=result.get("steps", 0),
            cost_seconds=report["cost_seconds"],
            fallback=report.get("fallback_reason"),
            dynamics=result.get("dynamics"),
            updates=result.get("updates", {}),
            outcome=report["outcome"],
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
                        and type(row.get("accepted")) is bool
                        and type(row.get("metric")) in (float, int, type(None))
                        and (
                            row.get("dynamics") is None
                            or (
                                isinstance(row.get("dynamics"), dict)
                                and all(
                                    k in row["dynamics"]
                                    for k in (
                                        "loss_slope",
                                        "loss",
                                        "validation",
                                        "best_epoch",
                                        "epochs_since_best",
                                    )
                                )
                            )
                        )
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
        limit = min(rnd.limits.get(k, 512 * 1024**2) for k in ("state_bytes", "state_upload_bytes_per_round"))
        size = sum(p.stat().st_size for p in state.rglob("*") if p.is_file())
        if size > limit and rnd.dataset_key == "B":
            # This includes cached rounds where no new projection was written.
            from drift import drop_prefixes
            drop_prefixes(state)
            report["projection_bytes"] = sum(p.stat().st_size for p in state.glob("*-projection.npz"))
            size = sum(p.stat().st_size for p in state.rglob("*") if p.is_file())
    except OSError:
        return False
    if size <= limit:
        rnd.save_state(state)
        return True
    return False
