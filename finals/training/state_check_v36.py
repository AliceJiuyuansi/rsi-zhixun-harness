"""Replay integrity for a saved state or an unchanged SDK mount."""
def state_ok(rec):
    if not rec.get("state_reused"):
        return rec["state_saved"]
    return (not rec["state_saved"] and rec["policy"] in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52")
            and rec["outcome"] == "hold" and rec["allowed"] == ["A8"]
            and rec["selected_id"] == rec["parent_id"] and rec["reused_measurement"]
            and rec["completed_trial_steps"] == 0 and not rec["results"]
            and len(rec["calls"]) == 1 and rec["calls"][0]["choice"] == "A8")
