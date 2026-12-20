"""Local workspace-v2 host for contract tests. Never copied into the submission."""
import base64
import hashlib
import io
import math
import json
import os
from pathlib import Path
from unittest.mock import patch

from contest_harness.round import Round
from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset
from baselines.train import metrics
import contest_submission

def digest(data):
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def online_c_host():
    """Use the decision version imported by the extracted submission, not the sampler name."""
    version = getattr(getattr(contest_submission, "d", None), "VERSION", "")
    release = version.removeprefix("lora_ver")
    if version == "lora_ver32":
        # Reproduce both the historic teacher-only replay and the actual veto.
        return os.environ.get("RSI_REPLAY_V32_C_ONLINE") == "1"
    return version.startswith("lora_ver") and release.isdecimal() and int(release) >= 33


def c_candidate_score(folder, validation):
    """Measure the submitted single-flight predictor, including any approximation."""
    from contest_harness.predict import serve_predictions

    labels = []

    def requests():
        with Path(validation).open(encoding="utf-8") as rows:
            for row in rows:
                sample = json.loads(row)
                labels.append(float(sample["answer"]))
                yield json.dumps({"task": "regression", "inputs": sample["inputs"]},
                                 allow_nan=False) + "\n"

    stream = io.StringIO()
    with patch("contest_harness.predict.model_dir", return_value=folder):
        serve_predictions(contest_submission.predict, requests(), stream)
    values = [json.loads(line)["outputs"]["value"] for line in stream.getvalue().splitlines()]
    if not labels or len(values) != len(labels) or not all(map(math.isfinite, values)):
        raise ValueError("incomplete or invalid C validation predictions")
    error = [p-y for p, y in zip(values, labels)]
    return {"rmse": math.sqrt(math.fsum(e*e for e in error)/len(error)),
            "mae": math.fsum(map(abs, error))/len(error)}


class LocalRun:
    """Round trips real SDK JSONL frames, measures uploaded bytes on the public split."""
    def __init__(self, work, key, model_name, parent, train_file, validation):
        self.work = Path(work)
        self.key = key
        self.model_name = model_name
        self.parent = parent
        self.train_file = train_file
        self.validation = validation
        self.state = None
        self.parents = {'local-start': self.parent}
        self.history, self.queries, self.candidates = [], [], []
        self.selected = 'local-start'
        self.summary_override = None
        self.token_limit = 512
        self.limits = {'artifact_upload_protocol': 'chunked-v1'}
        self.wall = 3600

    def step(self, callback):
        self.callback = callback
        self.uploads = {}
        self.index = len(self.history) + 1
        self.queries = []
        self.candidates = []
        self.record = None
        meta = Model.load(self.parent).meta
        cls = meta['task'] == 'classification'
        task = dict(task=meta['task'], metric='macro_f1' if cls else 'rmse',
                    metric_direction='higher' if cls else 'lower', public_projection={
                        'train_path': str(self.train_file), 'validation_path': str(self.validation)})
        sha = checkpoint_digest(self.parent)
        desc = dict(artifact_id=self.selected, artifact=dict(checkpoint_paths=[self.parent.name], code_paths=[]),
                    files=[dict(path=self.parent.name, sha256=sha)])
        self.pending = dict(protocol='contest.harness.workspace.v2', dataset_key=self.key, round_index=self.index,
                            prompt='本地协议验证。仅使用公开训练集拟合，验证集只做测量和决策。',
                            prompt_version='local', stage_id='offline', task_contract=task,
                            model_name=self.model_name, max_output_tokens=self.token_limit, parent_checkpoint_sha256=sha,
                            parent_artifact=desc, artifacts=[desc], resource_limits=self.limits, wall_seconds=self.wall,
                            state_path=str(self.state) if self.state else None, rounds_per_dataset=10)
        rnd = Round.start(self, self)
        rnd.parent.root = self.parent.parent
        with patch.dict(os.environ, CONTEST_WORK=str(self.work)):
            contest_submission.train(rnd)
        assert self.record and self.pending is None
        self.selected = self.record['selected_artifact_id']
        self.parent = self.parents[self.selected]
        self.history.append(dict(self.record, id=f'h-{self.index}'))
        return self.record

    def readline(self):
        value, self.pending = self.pending, None
        assert value is not None
        return json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n'

    def flush(self):
        pass

    def write(self, line):
        frame = json.loads(line)
        kind = frame['type']
        assert self.pending is None
        if kind == 'round_complete':
            self.record = frame['record']
            self.pending = dict(type='round_ack', accepted=True)
            return
        reply = dict(type=kind.replace('_request', '_response'), id=frame['id'])
        if kind == 'history_request':
            reply.update(records=self.history)
        elif kind == 'model_request':
            self.queries.append(frame)
            text = self.callback(frame)
            if isinstance(text, dict):
                text = json.dumps(text, ensure_ascii=False)
            reply.update(call_id=f'local-{self.index}-{len(self.queries)}',
                         response={'choices': [{'message': {'content': text}}]})
        elif kind == 'upload_begin_request':
            uid = str(len(self.uploads))
            folder = self.work / f'round-{self.index}-{uid}'
            folder.mkdir(parents=True)
            self.uploads[uid] = folder, frame['files']
            reply.update(upload_id=uid)
        elif kind == 'upload_chunk_request':
            folder, _ = self.uploads[frame['upload_id']]
            path = folder / frame['path']
            assert path.resolve().is_relative_to(folder.resolve())
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('ab') as out:
                assert out.tell() == frame['offset']
                out.write(base64.b64decode(frame['data_base64'], validate=True))
                reply.update(offset=out.tell())
        elif kind == 'upload_finish_request':
            folder, manifest = self.uploads[frame['upload_id']]
            for item in manifest:
                assert digest((folder / item['path']).read_bytes()) == item['sha256']
            reply.update(upload_id=frame['upload_id'])
        elif kind == 'state_request':
            self.state, manifest = self.uploads[frame['upload_id']]
            reply.update(state_sha256=digest(json.dumps(manifest).encode()))
        elif kind == 'candidate_request':
            assert frame['parent_checkpoint_sha256'] == checkpoint_digest(self.parent)
            self.candidates.append(frame)
            folder, _ = self.uploads[frame['upload_id']]
            name, = frame['artifact']['checkpoint_paths']
            path = folder / name
            if self.key == "C" and online_c_host():
                score = c_candidate_score(folder, self.validation)
            else:
                child = Model.load(path)
                val = read_dataset(self.validation, child.meta['task'], child.meta['classes'], child.meta['paths'], extend=True)
                score = metrics(child, val)
            aid = f'local-candidate-{self.index}-{len(self.candidates)}'
            self.parents[aid] = path
            reply.update(artifact_id=aid, summary={'metrics': score} if self.summary_override is None else self.summary_override)
        else:
            raise AssertionError(kind)
        self.pending = reply
