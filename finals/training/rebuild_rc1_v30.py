"""Rebuild only the v30 experimental control, outside the shipping tree."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copytree, copyfile, ignore_patterns
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import package

PROBE = "55f16fb44cfdff0f004d1a8021d185857e726d058a8a15d03253a21bc32e6697"
FINAL = "606616be1a7f9e0675ecaccbb180e8babf3b40ecd4b08d3f785dd577a9e4d562"


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new directory outside the repository")
    out = cli.parse_args().output.resolve()
    if out.exists() or out.is_relative_to(ROOT.parent):
        raise ValueError("choose a fresh directory outside the repository")
    target = out/"finals"
    copytree(ROOT, target, ignore=ignore_patterns("dist", "__pycache__", "*.pyc"))
    for name in ("device_state.py", "response_v30.py"):
        copyfile(target/"variants/lora_ver30_rc1/src"/name, target/package.PACKAGES["lora_ver30"]["src/"+name])
    # The two control runs predate the 10-token SDK replay cap for v30.
    # Only the private replay tool changes here, never the contents of the ZIP.
    replay = target/"training/evaluate_v15.py"
    source = replay.read_text()
    suffix = '"27", "28", "29", "30", "31"):'
    if source.count(suffix) != 2:
        raise ValueError("unexpected sampler cap in SDK replay tool")
    replay.write_text(source.replace(suffix, '"27", "28", "29", "31"):'))
    manifest = target/"SHA256SUMS"
    line = FINAL+"  lora_ver30.zip"
    s = manifest.read_text()
    if s.count(line) != 1:
        raise ValueError("unexpected release manifest")
    manifest.write_text(s.replace(line, PROBE+"  lora_ver30.zip"))
    package.ROOT = target
    package.build("lora_ver30", target/"dist")
    if sha256((target/"dist/lora_ver30.zip").read_bytes()).hexdigest() != PROBE:
        raise ValueError("cannot reproduce trial ZIP")
    (out/"EXPERIMENT_ONLY.txt").write_text("Training control only. Do not submit this ZIP.\n")


if __name__ == "__main__":
    main()
