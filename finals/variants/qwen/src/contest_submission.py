"""Qwen-led workspace v2 training and inference."""
from functools import lru_cache
from pathlib import Path
import os
import tempfile
import math
import time

from baselines.model import Model, checkpoint_digest
from baselines.predict import predict as infer
import decision as d
import evidence
import experiments


@lru_cache(maxsize=2)
def load(path):
    return Model.load(path)


def predict(sample, model_dir):
    root = Path(model_dir).resolve()
    paths = (sample.context or {}).get('artifact', {}).get('checkpoint_paths')
    if not paths:
        paths = [str(p.relative_to(root)) for p in root.rglob('*.npz')]
    name, = [p for p in paths if p.endswith('.npz')]
    path = (root / name).resolve()
    path.relative_to(root)
    out = infer(load(path), sample.inputs)['outputs']
    if sample.task == 'classification':
        # Match NumPy's first argmax when probabilities are exactly tied.
        winner = max(out, key=lambda item: item['score'])
        for item in out:
            if item is not winner and item['score'] == winner['score']:
                item['score'] = math.nextafter(item['score'], 0.0)
    return out


class Session:
    def __init__(self, rnd, root):
        self.deadline = time.monotonic() + (rnd.wall_seconds if rnd.wall_seconds is not None else math.inf)
        self.rnd = rnd
        self.root = root
        self.history = rnd.history()
        self.state, self.recent = d.remember(rnd, root, self.history)
        name, = [p for p in rnd.parent.descriptor['checkpoint_paths'] if p.endswith('.npz')]
        self.parent = Model.load(rnd.parent.path(name))
        self.meta = self.parent.meta
        self.metric = rnd.task.get('metric')
        self.sign = 1 if rnd.task.get('metric_direction') == 'higher' else -1
        self.calls, self.results = [], {}
        self.report = dict(policy=d.VERSION, dataset=rnd.dataset_key, round=rnd.round_index,
                           model=rnd.model_name, parent_id=rnd.parent.artifact_id,
                           parent_sha256=rnd.parent.checkpoint_sha256, metric=self.metric,
                           calls=self.calls, results=self.results, selected='P')
        self.selected_id = rnd.parent.artifact_id
        self.hypothesis = '保留当前父模型'
        self.space = dict(modes=experiments.modes(self.parent), epochs=[1, 12], lr=[0.0001, 0.012],
                          batch=[16, 32, 64, 128, 256], total_epochs=d.EPOCH_BUDGET)

    def near_deadline(self):
        return time.monotonic() + 2.0 >= self.deadline

    def decide(self, phase, prompt, ctx):
        # Only malformed model content is repairable. Never retry uncertain SDK RPCs.
        for _ in range(2):
            if len(self.calls) >= 3 or (self.calls and self.near_deadline()):
                break
            raw = d.ask(self.rnd, phase, prompt, ctx, self.calls)
            try:
                answer = d.parse(raw)
                if phase == 'plan':
                    d.check_trials(self.parent, answer)
                else:
                    d.check_review(self.parent, answer, ctx)
            except (ValueError, RecursionError, OverflowError) as exc:
                repair = {'rule': 'valid_json_and_allowed_action'}
                if str(exc) == 'epoch budget' and phase == 'plan':
                    repair = dict(rule='total_epochs', requested=sum(t['epochs'] for t in answer['trials']),
                                  limit=d.EPOCH_BUDGET)
                elif str(exc) in ('unsupported training mode', 'ineligible selection', 'duplicate', 'invalid batch size'):
                    repair['rule'] = str(exc)
                self.calls[-1]['error'] = repair
                ctx = dict(ctx, repair=repair)
                if phase == 'review' and 'refine_space' in ctx:
                    ctx.pop('refine_space')
                    prompt = d.REVIEW
                prompt += '修正repair标出的违规项。只输出紧凑JSON。'
                continue
            self.calls[-1]['decision'] = answer
            return answer
        return None

    def run(self):
        contract = self.rnd.task
        cls = self.meta['task'] == 'classification'
        expected = ('macro_f1', 'higher') if cls else ('rmse', 'lower')
        if (contract.get('task') != self.meta['task'] or self.meta.get('profile') != self.rnd.dataset_key
                or (self.metric, contract.get('metric_direction')) != expected):
            return self.data_hold('contract_mismatch')
        try:
            self.train_set, self.val = evidence.load_splits(self.parent, self.rnd.data.train_path,
                                                          self.rnd.data.validation_path)
            diagnosis = evidence.diagnose(self.parent, self.train_set, self.val)
        except (ValueError, OSError, ArithmeticError) as exc:
            return self.data_hold(type(exc).__name__)
        diagnosis = d.diagnosis_for_policy(diagnosis)
        self.report['parent_val'] = diagnosis['val']
        self.before = diagnosis['val'][self.metric]
        self.report.update(before=self.before, train_sha256=self.train_set['sha256'],
                           validation_sha256=self.val['sha256'])
        recent = d.recall(self.recent, self.val['sha256'], self.report['parent_sha256'], self.train_set['sha256'])
        self.context = dict(dataset=self.rnd.dataset_key, round=self.rnd.round_index,
                            rounds_left=max(0, self.rnd.frame.get('rounds_per_dataset', 10) - self.rnd.round_index),
                            unit=contract.get('target_unit') or {'A': 'class', 'B': 'minutes', 'C': 'cycles'}[self.rnd.dataset_key],
                            metric=self.metric, direction=self.rnd.task['metric_direction'],
                            diagnosis=diagnosis,
                            parent_epochs=self.meta['epochs'], parent_lr=self.meta['learning_rate'],
                            parent_batch=self.meta['batch_size'], experience=recent, space=self.space)
        self.domain = d.CLASSIFICATION if cls else d.REGRESSION
        plan = self.decide('plan', d.PLAN + self.domain, self.context)
        if plan is None:
            return self.finish('invalid_plan', '模型方案无效，不启动默认训练')
        trials = plan['trials']
        self.hypothesis = plan['why']
        if not trials:
            return self.finish('hold', self.hypothesis)
        for key, spec in zip('XY', trials):
            if self.near_deadline():
                return self.finish('budget_hold', '剩余时间不足，保留父模型')
            self.trial(key, spec)
        self.review()

    def data_hold(self, error):
        self.report['data_error'] = error
        d.ask(self.rnd, 'data_hold', '输入校验未通过，无法可靠训练。请简短指出下轮应复核的条件。',
              dict(dataset=self.rnd.dataset_key, error=error), self.calls)
        self.calls[-1]['advisory_only'] = True
        return self.finish('data_hold', f'数据或任务校验失败（{error}），未训练，保留父模型')

    def trial(self, key, spec):
        folder = self.root / key
        folder.mkdir()
        path = folder / 'checkpoint.npz'
        try:
            model, losses = experiments.fit_trial(self.parent, self.train_set, spec)
            if not all(math.isfinite(loss) for loss in losses):
                raise ValueError('nonfinite loss')
            val = evidence.score(model, self.val)
            model.save(path)
        except (ArithmeticError, ValueError, OSError) as exc:
            self.results[key] = dict(spec=spec, error=type(exc).__name__, source=self.calls[-1]['call_id'])
            return
        self.results[key] = dict(spec=spec, val=val, gain=self.sign * (val[self.metric] - self.before),
                                 loss=[losses[0], losses[-1]], steps=model.meta['steps'] - self.meta['steps'],
                                 source=self.calls[-1]['call_id'], sha256=checkpoint_digest(path))

    def review(self):
        if self.near_deadline():
            return self.finish('budget_hold', '不足以继续复核，保留父模型')
        eligible = ['P'] + [k for k, result in self.results.items() if result.get('gain', 0) > 0]
        summary = {k: {f: v for f, v in result.items() if f not in ('sha256', 'source')}
                   for k, result in self.results.items()}
        ctx = dict(dataset=self.rnd.dataset_key, round=self.rnd.round_index, metric=self.metric,
                   direction=self.rnd.task['metric_direction'], hypothesis=self.hypothesis[:64],
                   parent=self.context['diagnosis']['val'], results=summary, eligible=eligible)
        remaining = d.EPOCH_BUDGET - sum(t['spec']['epochs'] for t in self.results.values())
        prompt = d.REVIEW
        if remaining and 'Z' not in self.results and len(self.calls) == 1:
            ctx['refine_space'] = dict(self.space, total_epochs=remaining, epochs=[1, min(12, remaining)])
            prompt += d.REFINE + self.domain
        answer = self.decide('review', prompt, ctx)
        if answer is None:
            return self.finish('invalid_review', '无有效模型选择，保留父模型')
        if self.near_deadline():
            return self.finish('budget_hold', '剩余时间不足，保留父模型')
        if 'refine' in answer:
            self.hypothesis = answer['why']
            self.trial('Z', answer['refine'])
            return self.review()
        if answer['pick'] == 'P':
            return self.finish('hold', answer['why'])
        self.submit(answer['pick'])

    def submit(self, key):
        result = self.results[key]
        proposal = next(c for c in self.calls if c['call_id'] == result['source'])
        self.hypothesis = proposal['decision']['why']
        limit = min(self.rnd.limits.get(k, 512 * 1024**2) for k in
                    ('artifact_bytes', 'candidate_upload_bytes_per_round'))
        if (self.root / key / 'checkpoint.npz').stat().st_size > limit:
            return self.finish('budget_hold', '候选超出上传预算，保留父模型')
        submitted = self.rnd.submit_candidate(
            self.root / key, checkpoint_paths=['checkpoint.npz'], code_paths=[],
            predict_argv=['python3', '/app/harness.py', 'predict'], hypothesis=self.hypothesis,
            change_summary=f'{key} {d.encode(result["spec"])}', seed=self.meta['seed'],
            configuration=dict(policy=d.VERSION, trial=key, spec=result['spec'],
                               proposed_by=result['source'], selected_by=self.calls[-1]['call_id']))
        self.report['candidate_id'] = submitted['artifact_id']
        summary = submitted.get('summary') or {}
        metrics = summary.get('metrics', summary) if isinstance(summary, dict) else None
        if not isinstance(metrics, dict):
            return self.finish('host_veto', '无法解析平台验证摘要')
        value = metrics.get(self.metric)
        if self.metric in metrics and (type(value) not in (int, float) or not 0 <= value < math.inf
                                       or (self.sign > 0 and value > 1)):
            return self.finish('host_veto', '平台主指标无效')
        self.report['host_metric'] = value
        if value is not None and self.sign * (value - self.before) <= 0:
            return self.finish('host_veto', '平台回执未证实提升，保留父模型')
        self.report['selected'] = key
        self.selected_id = submitted['artifact_id']
        measured = value if value is not None else result['val'][self.metric]
        source = '平台回执' if value is not None else '本地公开验证'
        self.finish('adopt', f'模型选择 {key}。{source} {self.metric}，父模型 {self.before:.8g}，候选 {measured:.8g}。')

    def finish(self, outcome, reason):
        key = self.report['selected']
        self.report.update(outcome=outcome, selected_id=self.selected_id)
        if outcome in ('adopt', 'hold'):
            self.report['selected_by'] = self.calls[-1]['call_id']
            gains = {'P': 0.0, **{k: t['gain'] for k, t in self.results.items() if 'gain' in t}}
            self.report['local_gain_gap'] = max(gains.values()) - gains[key]
        change = f'同父实验 {len(self.results)} 个，保留父模型'
        if key != 'P':
            change = f'采用 {key} {d.encode(self.results[key]["spec"])}'
        self.report['state_saved'] = not self.near_deadline() and d.save(self.rnd, self.state, self.recent, self.report)
        self.rnd.finish(selected_artifact_id=self.selected_id, reason=reason,
                        hypothesis=self.hypothesis, change_summary=change, configuration=self.report,
                        seed=self.meta['seed'], history_ids=[h['id'] for h in self.history],
                        model_call_ids=list(self.rnd.call_ids))


def train(rnd):
    with tempfile.TemporaryDirectory(dir=os.environ.get('CONTEST_WORK', '/workspace')) as tmp:
        Session(rnd, Path(tmp)).run()