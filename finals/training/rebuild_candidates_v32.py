"""Reproduce either early ver32 training experiment without changing a release."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copytree, copyfile, ignore_patterns
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import package

CONTROLS = {
    "rc7": "1ed35f8d71ff1c94734dced3e8d6b4a347f6e18a005307405714c58907ada891",
    "rc8": "78a42d81d2f3cb50e46eae7b1d4a8976377e42e0a32693dc86afaf5245cda783",
}
FINAL = "daa981cac6e0f1bdbcf09d22628fe8f5ba851587a3133806be30831fa0086f93"


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("candidate", choices=CONTROLS)
    cli.add_argument("output", type=Path, help="new directory outside the repository")
    args = cli.parse_args()
    out = args.output.resolve()
    expected = CONTROLS[args.candidate]
    if out.exists() or out.is_relative_to(ROOT.parent):
        raise ValueError("choose a fresh directory outside the repository")
    target = out/"finals"
    copytree(ROOT, target, ignore=ignore_patterns("dist", "__pycache__", "*.pyc"))
    # In later releases the ver32 inputs live in the archive map. Patch
    # that private copy, leaving all current and archived sources intact.
    targets = package.PACKAGES["lora_ver32"]
    for source in ("src/device_state.py", "src/lifetime_v32.py"):
        copyfile(target/"variants/lora_ver32-rc8"/source, target/targets[source])
    if args.candidate == "rc7":
        source = "src/baselines/data.py"
        copyfile(target/"variants/lora_ver31"/source, target/targets[source])
    manifest = target/"SHA256SUMS"
    line = FINAL+"  lora_ver32.zip"
    s = manifest.read_text()
    if s.count(line) != 1:
        raise ValueError("unexpected release manifest")
    manifest.write_text(s.replace(line, expected+"  lora_ver32.zip"))
    package.ROOT = target
    package.build("lora_ver31", target/"dist")
    package.build("lora_ver32", target/"dist")
    if sha256((target/"dist/lora_ver32.zip").read_bytes()).hexdigest() != expected:
        raise ValueError("cannot reproduce control ZIP")
    (out/"EXPERIMENT_ONLY.txt").write_text("Training control only. Do not submit.\n")


if __name__ == "__main__":
    main()
