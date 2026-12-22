"""Compare one model on dev prompts and the v14 ZIP. Store outputs privately."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from replay_transfer import ROOT, append, replay


def serve():
    # Runs in the authenticated service environment, not the contest runtime.
    import sampler
    import pytrio as trio
    tokenizer = sampler.Tokenizer.from_file(str(args.tokenizer/"tokenizer.json"))
    template = sampler.SandboxedEnvironment().from_string(
        sampler.read(args.tokenizer/"tokenizer_config.json")["chat_template"])
    uri = None if args.weights is None else sampler.read(args.weights)["uri"]
    client = trio.ServiceClient().create_sampling_client(sampler.MODEL, model_path=uri)

    def infer(messages):
        text = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        obs = json.loads(messages[-1]["content"]) if args.short_c else {}
        short = obs.get("task") == "C" or (args.short_retry and obs.get("task") == "B" and "retry" in obs)
        params = trio.SamplingParams(
            max_tokens=2 if args.short_hold and obs.get("choices") == ["hold"] else 10 if short else 40,
            temperature=0, top_p=1, stop=["<|im_end|>", "<|endoftext|>"])
        # Offline replay only. A timeout can leave a billable request in
        # flight. Retry the identical prompt on the same sampler if enabled.
        retries = int(os.environ.get("REPLAY_SAMPLE_RETRIES", "0"))
        if not 0 <= retries <= 2:
            raise ValueError("unsupported retry count")
        for attempt in range(retries+1):
            try:
                result = client.sample(trio.ModelInput.from_ints(ids), sampling_params=params).result(
                    timeout=25 if retries else 900)
                break
            except TimeoutError:
                if attempt == retries:
                    raise
                print("sampler response timeout, repeating prompt", file=sys.stderr, flush=True)
        seq, = result.sequences
        raw = seq.text if seq.text is not None else tokenizer.decode(seq.tokens)
        return dict(messages=messages, model=uri or sampler.MODEL, sampling_run=client.sampling_run_cuid,
                    raw=raw, input=result.input_tokens, output=result.output_tokens)

    with ThreadPoolExecutor(3) as pool:
        for line in sys.stdin:
            for result in pool.map(infer, json.loads(line)):
                print(json.dumps(result, ensure_ascii=False), flush=True)


def evaluate():
    archive = ROOT/"dist/lora_ver14.zip"
    audit = json.loads((args.panel/"audit.json").read_text())
    raw = (args.panel/"meta.json").read_bytes()
    assert audit["archive"] == sha256(archive.read_bytes()).hexdigest()
    assert sha256(raw).hexdigest() == audit["sha256"]
    # Only for offline recovery from a terminated sampling process. The ZIP
    # never receives this code. Require the same run inputs, order and model.
    prior, saved = [], []
    if args.prior:
        assert (args.prior/"sdk/zip.sha256").read_text() == audit["archive"]
        for entries, file in [(prior,"calls.jsonl"), (saved,"dev.jsonl")]:
            if (args.prior/file).exists():
                entries.extend(map(json.loads, (args.prior/file).read_text().splitlines()))
        model = json.loads(args.weights.read_bytes())["uri"] if args.weights else "Qwen/Qwen3.5-4B"
        assert all(r["model"] == model for r in prior+saved)
    if args.previous and (not args.sparse or args.prior):
        raise ValueError("previous version is for fresh sparse trajectory comparison only")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with subprocess.Popen([str(args.python), "-Bu", __file__, *sys.argv[1:], "--serve"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as server:
        def sample(batch):
            print(json.dumps(batch), file=server.stdin, flush=True)
            for _ in batch:
                yield json.loads(server.stdout.readline())

        def callback(frame):
            if prior:
                result = prior.pop(0)
                assert result["messages"] == frame["messages"]
                result["recovered"] = True
            else:
                result, = sample([frame["messages"]])
            append(args.output/"calls.jsonl", result)
            return result["raw"]

        with tempfile.TemporaryDirectory() as tmp:
            replay(args.data, "v13" if args.previous else "v14", args.output/"sdk", Path(tmp), args.tail, callback, sparse=args.sparse)
            import selector
            dev = [r for r in json.loads(raw) if r["split"] == "dev"]
            if args.sparse:
                dev = []
            batch = [selector.transfer_messages(r["obs"]) for r in dev]
            assert not prior
            def responses():
                for r in saved:
                    yield dict(r, recovered=True)
                if len(saved) < len(batch):
                    yield from sample(batch[len(saved):])
            for row, msgs, result in zip(dev, batch, responses(), strict=True):
                assert result["messages"] == msgs
                assert sha256(selector.dump(msgs).encode()).hexdigest() == row["prompt"]
                names = selector.names(row["obs"])
                mapping = {names[k]: k for k in row["obs"]["choices"]}
                label, why = selector.parse(result["raw"], mapping)
                choice = mapping.get(label, next(iter(row["obs"]["choices"])))
                append(args.output/"dev.jsonl", dict(result, id=row["id"], task=row["task"],
                       prompt=row["prompt"], choice=choice, fallback=why, target=row["label"],
                       effective=row["effective"][choice], before=row["before"]))
        server.stdin.close()
        if server.wait(timeout=30):
            raise RuntimeError("sampling process failed")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    for key in ["data", "panel", "tokenizer", "python", "output"]:
        cli.add_argument(key, type=Path)
    cli.add_argument("--weights", type=Path, help="private receipt with uri, omit for base")
    cli.add_argument("--tail", type=int, default=390, choices=[390, 780])
    cli.add_argument("--prior", type=Path, help="offline recovery from a terminated run")
    cli.add_argument("--previous", action="store_true", help="use ver13 for sparse C comparison")
    cli.add_argument("--sparse", action="store_true", help="25 observations from held-out C only")
    cli.add_argument("--short-retry", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--short-hold", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--short-c", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--execute", action="store_true", required=True, help="use the paid service")
    args = cli.parse_args()
    (serve if args.serve else evaluate)()
