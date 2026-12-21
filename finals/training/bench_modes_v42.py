"""Repeat the A stress panels using the registered ver41 classifier and ver42.

From finals run python training/bench_modes_v42.py DATA/A/public. The
previous implementation is loaded from the version's preserved source.
The proxy groups come only from the training set. The public validation
split is evaluated after the fit, without adapting model parameters.
"""
from contextlib import redirect_stdout
from importlib.util import spec_from_file_location, module_from_spec
import io
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import audit_a41 as panel
import verify_a41 as extra


def compare():
    spec = spec_from_file_location("signals41", ROOT/"variants/lora_ver41/src/signals.py")
    prior = module_from_spec(spec)
    spec.loader.exec_module(prior)

    def previous(train):
        return prior.fit(panel.parent, train, prior.PLANS["A"]["A0"]).meta

    log = io.StringIO()
    with patch.object(panel, "old", previous), patch.object(extra, "old", previous), redirect_stdout(log):
        panel.probe()
        extra.verify()
    print(log.getvalue().replace("v41_", "v42_").replace("v40_", "v41_"), end="")


if __name__ == "__main__":
    compare()
