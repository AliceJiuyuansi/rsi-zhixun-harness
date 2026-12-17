"""Build source-only CPU Harness ZIPs using the official contest SDK."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from contest_harness.cli import validate_zip

ROOT = Path(__file__).resolve().parent
PACKAGES = json.loads((ROOT / "packages.json").read_text())
for mode in ("reuse", "gated"):
    PACKAGES[f"lora_ver2-{mode}-signal-v4"] = PACKAGES["lora_ver2-full-signal-v4"]
PACKAGES["lora_ver3_1-signal-v4"] = PACKAGES["lora_ver3-signal-v4"]


def build(name, dest):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for target, source in PACKAGES[name].items():
            path = ROOT / source
            if path.resolve() != path or not path.is_relative_to(ROOT) or ".." in path.parts:
                raise ValueError(source)
            if target != "harness.toml" and not (
                target.startswith("src/") and ".." not in target and target.endswith((".py", ".json"))
            ):
                raise ValueError(target)
            content = path.read_bytes()
            if name.startswith("lora_ver2-") and target == "src/contest_submission.py":
                if content.count(b'MODE = "full"') != 1:
                    raise ValueError("expected exactly one v2 mode declaration")
                content = content.replace(b'MODE = "full"', f'MODE = "{name.split("-")[1]}"'.encode())
            info = ZipInfo(target)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)
    data = buffer.getvalue()
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / (name + ".zip")
    if output.exists():
        if output.read_bytes() != data:
            raise FileExistsError(f"{output} differs. Choose a new output directory.")
    else:
        with output.open("xb") as f:
            f.write(data)
    report = validate_zip(output)
    if not report["valid"]:
        raise ValueError(report["errors"])
    print(hashlib.sha256(data).hexdigest(), output.name, sep="  ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=[*PACKAGES, "all"], default="lab60_guarded", nargs="?")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    for version in sorted(PACKAGES) if args.name == "all" else [args.name]:
        build(version, args.out)
