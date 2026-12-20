"""Rebuild only the pre-release v29 sampler experiment, outside the shipping tree."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copytree, copyfile, ignore_patterns
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import package

PROBE = "f964de4dc7f32ca7d9be7e991d3c734bca2c81d87d1d525d2f86b4ae6245e4c1"
FINAL = "8900d9a02333a350f43e14470d7882da365c7e4a1fb9ecbe9899f240bfa623b9"


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new directory outside the repository")
    out = cli.parse_args().output.resolve()
    if out.exists() or out.is_relative_to(ROOT.parent):
        raise ValueError("choose a fresh directory outside the repository")
    target = out/"finals"
    copytree(ROOT, target, ignore=ignore_patterns("dist", "__pycache__", "*.pyc"))
    for name in ("device_state.py", "health_v29.py"):
        copyfile(target/"variants/lora_ver29_probe/src"/name, target/package.PACKAGES["lora_ver29"]["src/"+name])
    manifest = target/"SHA256SUMS"
    line = FINAL+"  lora_ver29.zip"
    s = manifest.read_text()
    if s.count(line) != 1:
        raise ValueError("unexpected release manifest")
    manifest.write_text(s.replace(line, PROBE+"  lora_ver29.zip"))
    package.ROOT = target
    package.build("lora_ver29", target/"dist")
    if sha256((target/"dist/lora_ver29.zip").read_bytes()).hexdigest() != PROBE:
        raise ValueError("cannot reproduce trial ZIP")
    (out/"EXPERIMENT_ONLY.txt").write_text("Training control only. Do not submit this ZIP.\n")


if __name__ == "__main__":
    main()
