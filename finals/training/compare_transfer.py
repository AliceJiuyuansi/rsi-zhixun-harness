"""Evaluate an existing sampler on a held-out transfer panel. No official evaluations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import sampler as api


def compare(panel, tokenizer, weights, output):
    rows = api.read(panel/"meta.json")
    audit = api.read(panel/"audit.json")
    assert api.digest(panel/"meta.json") == audit["sha256"] and audit["policy"] == "lora_ver6"
    api.tok = api.Tokenizer.from_file(str(tokenizer/"tokenizer.json"))
    api.template = api.SandboxedEnvironment().from_string(api.read(tokenizer/"tokenizer_config.json")["chat_template"])
    path = api.read(weights)["uri"]
    tests = [r for r in rows if r["split"] == "dev"]
    previous = {}
    if output.exists():
        previous = {row["id"]: row for row in map(json.loads, output.read_text().splitlines())}
    for row in tests:
        if row["id"] in previous:
            record = previous[row["id"]]
            assert record["model"] == path and record["prompt"] == row["prompt"]
            assert record["panel"] == audit["sha256"]
    missing = [r for r in tests if r["id"] not in previous]
    if not missing:
        return
    service = api.trio.ServiceClient()
    client = service.create_sampling_client(api.MODEL, model_path=path)

    def predict(row):
        _, ids = api.prompt(row)
        start = time.monotonic()
        result = client.sample(api.trio.ModelInput.from_ints(ids), sampling_params=api.trio.SamplingParams(
            max_tokens=40, temperature=0, top_p=1, stop=["<|im_end|>", "<|endoftext|>"])).result(timeout=240)
        seq, = result.sequences
        raw = seq.text if seq.text is not None else api.tok.decode(seq.tokens)
        action, error = api.s.parse(raw, row["obs"]["choices"])
        if error:
            action = next(iter(row["obs"]["choices"]))
        return dict(id=row["id"], task=row["task"], model=path, prompt=row["prompt"], panel=audit["sha256"],
                    sampling_run=client.sampling_run_cuid, raw=raw, choice=action, fallback=error,
                    target=row["label"], before=row["before"], effective=row["effective"][action],
                    input=result.input_tokens, output=result.output_tokens, seconds=time.monotonic()-start)
    with ThreadPoolExecutor(3) as pool:
        for result in pool.map(predict, missing):
            api.append(output, result)
            print(result["id"], result["choice"], result["fallback"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    for key in ("panel", "tokenizer", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    compare(args.panel, args.tokenizer, args.weights, args.output)
