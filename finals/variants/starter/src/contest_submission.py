"""Onsite starter. Uses organizer CPU baseline and SDK 1.0.10."""
import json, os, tempfile
from functools import lru_cache
from pathlib import Path
from baselines.train import train_run
from baselines.model import Model
from baselines.predict import predict as infer

@lru_cache(maxsize=2)
def load(path):
    return Model.load(path)

def predict(sample, model_dir):
    desc = (sample.context or {}).get('artifact', {})
    paths = desc.get('checkpoint_paths') or [str(p.relative_to(model_dir)) for p in Path(model_dir).rglob('*.npz')]
    name, = [p for p in paths if p.endswith('.npz')]
    path = (Path(model_dir)/name).resolve()
    path.relative_to(Path(model_dir).resolve())
    out = infer(load(path), sample.inputs)['outputs']
    if sample.task == 'regression':
        out['value'] = max(0.0, out['value'])
    return out

def fit(key, train_path, val_path, directory, parent, epochs, stage):
    report = train_run(key, train_path, val_path, directory, resume=parent, epochs=epochs, stage_id=stage)
    metric = 'macro_f1' if key == 'A' else 'rmse'
    before, after = [report['validation_'+side][metric] for side in ('before','after')]
    better = after > before if key == 'A' else after < before
    return report, better

def train(rnd):
    history = rnd.history()
    path, = [p for p in rnd.parent.descriptor['checkpoint_paths'] if p.endswith('.npz')]
    parent = rnd.parent.path(path)
    key = rnd.dataset_key
    meta = Model.load(parent).meta
    context = dict(dataset=key, round=rnd.round_index, task=meta['task'], epochs_done=meta['epochs'],
                   learning_rate=meta['learning_rate'], recent=str(history[-2:])[:1600])
    reply = rnd.model([{'role':'user','content':'根据训练阶段和历史，给出本轮续训遍数。只返回 JSON 对象，epochs 取整数 1 到 3。'+json.dumps(context,ensure_ascii=False)}],max_tokens=min(128,rnd.max_output_tokens),temperature=0)
    try:
        epochs = json.loads(reply.text)['epochs']
        if type(epochs) is not int or not 1 <= epochs <= 3:
            raise ValueError
        fallback = False
    except (ValueError, KeyError, TypeError):
        epochs, fallback = 1, True
    with tempfile.TemporaryDirectory(dir=os.environ.get('CONTEST_WORK','/workspace')) as tmp:
        directory = Path(tmp)/'candidate'
        report, better = fit(key,rnd.data.train_path,rnd.data.validation_path,directory,parent,epochs,rnd.stage_id)
        config = dict(epochs=epochs,fallback=fallback,call_id=reply.call_id,before=report['validation_before'],after=report['validation_after'])
        common = dict(hypothesis='短程续训有望改善当前工况主指标',change_summary=f'继承父模型与优化器，续训 {epochs} 遍',configuration=config,seed=report['seed'])
        selected = rnd.parent.artifact_id
        if better:
            submitted = rnd.submit_candidate(directory,checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=['python3','/app/harness.py','predict'],**common)
            selected = submitted['artifact_id']
        rnd.finish(selected_artifact_id=selected,reason='公开验证主指标改善，选择候选' if better else '公开验证主指标未改善，保留父模型',history_ids=[h['id'] for h in history],model_call_ids=list(rnd.call_ids),**common)
