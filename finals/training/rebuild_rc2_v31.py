"""Reproduce the ver31 pre-recovery experiment without changing a release."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copytree, copyfile, ignore_patterns
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import package

CONTROL = "2b32509636fe1ec68e9bb0a1436be14563ac1ffd0393cc0fde8ebd9b587dd7aa"
FINAL = "4d89463d27867e3143920620c4e704b9fa81990380f12b58d1f6d5b79d030982"


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new directory outside the repository")
    out = cli.parse_args().output.resolve()
    if out.exists() or out.is_relative_to(ROOT.parent):
        raise ValueError("choose a fresh directory outside the repository")
    target = out/"finals"
    copytree(ROOT, target, ignore=ignore_patterns("dist", "__pycache__", "*.pyc"))
    source = "src/bearing_v31.py"
    copyfile(target/"variants/lora_ver31_rc2"/source, target/package.PACKAGES["lora_ver31"][source])
    manifest = target/"SHA256SUMS"
    line = FINAL+"  lora_ver31.zip"
    s = manifest.read_text()
    if s.count(line) != 1:
        raise ValueError("unexpected release manifest")
    manifest.write_text(s.replace(line, CONTROL+"  lora_ver31.zip"))
    package.ROOT = target
    package.build("lora_ver30", target/"dist")
    package.build("lora_ver31", target/"dist")
    if sha256((target/"dist/lora_ver31.zip").read_bytes()).hexdigest() != CONTROL:
        raise ValueError("cannot reproduce control ZIP")
    (out/"EXPERIMENT_ONLY.txt").write_text("Training control only. Do not submit.\n")


if __name__ == "__main__":
    main()
