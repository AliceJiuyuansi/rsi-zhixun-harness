"""Rebuild the isolated training snapshot and verify transfer to the final C readout."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT/"dist/lora_ver40-fit.zip"
FINAL = ROOT/"dist/lora_ver40.zip"


def stamp(path):
    digest = sha256(path.read_bytes()).hexdigest()
    if f"{digest}  {path.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError(f"unregistered {path.name}")
    return digest


def check(training_digest, candidate_digest):
    """Detect drift beyond the registered, post-training industrial readout."""
    if training_digest == candidate_digest == stamp(FINAL):
        return
    if training_digest != stamp(FIT) or candidate_digest != stamp(FINAL):
        raise ValueError("archive mismatch")
    with ZipFile(FIT) as a, ZipFile(FINAL) as b:
        left = set(a.namelist())
        if left | {"src/terminal_v40.py"} != set(b.namelist()):
            raise ValueError("unexpected file set")
        changed = {key for key in left if a.read(key) != b.read(key)}
        if changed != {"src/device_state.py"}:
            raise ValueError(f"unexpected changes {changed}")


def prepare(folder):
    check(stamp(FIT), stamp(FINAL))
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copytree(ROOT/"training", folder/"training", ignore=shutil.ignore_patterns("__pycache__"))
    with ZipFile(FIT) as archive:
        archive.extractall(folder)
    (folder/"dist").mkdir()
    shutil.copyfile(FIT, folder/"dist/lora_ver40.zip")
    (folder/"SHA256SUMS").write_text(f"{stamp(FIT)}  lora_ver40.zip\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="new private folder outside the checkout")
    prepare(cli.parse_args().folder)
