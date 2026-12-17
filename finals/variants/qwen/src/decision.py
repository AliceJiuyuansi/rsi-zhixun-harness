"""Structured policy interface. All decisions are data, never executable text."""
import hashlib
import json
from baselines.data import json_value
from experiments import validate_spec

VERSION = 'qwen-policy-v2'
EPOCH_BUDGET = 16
PLAN = (
    '你决定如何续训P。目标是改善val，train仅供对照。shift是全局特征偏移幅度，不能按类解读。'
    '历史gain正为改善，delta为候选减父件。避免重复同父失败。plain原样，hard重复训练难例。'
    '只输出JSON {"trials":[{"mode":"plain","epochs":2,"lr":0.003,"batch":64}],"why":"一句可检验假设"}。'
    '可用[]保留P，或做1至2个不同的同父实验，尽量只改一个变量。lr为绝对值。'
    '单组1至12遍。两组epochs之和最多16，同遍数对照每组最多8遍。why限30字。'
)
CLASSIFICATION = '按val各类召回判断。balanced补少数类，focus_重复指定类。'
REGRESSION = 'bias=预测减真值。low_rul是最低四分位。short重复最短三分之一，over重复高估样本，hard按绝对误差。'


def diagnosis_for_policy(raw):
    # Preserve supported class alternatives. Signed feature rankings stay outside the prompt.
    train = {k: v for k, v in raw['train'].items() if k in ('macro_f1', 'rmse', 'bias')}
    return dict(val=raw['val'], val_n=raw['val_n'], train_n=raw['train_n'], train=train,
                shift={'mean_abs_z': raw['shift']['mean_abs_z']})


def slice_delta(parent, candidate):
    if 'low_rul' in parent:
        return {k: round(candidate['low_rul'][k] - parent['low_rul'][k], 5) for k in ('over_n', 'bias')}
    classes = {k: v['recall'] for k, v in parent['by_label'].items() if v['n']}
    if not classes:
        return {}
    weak = min(classes, key=classes.get)
    diff = {k: round(candidate['by_label'][k]['recall'] - v, 4) for k, v in classes.items()}
    worst = min(diff, key=diff.get)
    keys = [weak] + ([worst] if diff[worst] < 0 else [])
    return {'recall': {k: diff[k] for k in keys}}


def recall(records, projection, parent=None, train=None):
    # Keep the latest comparable round and one prior action for each sign, same parent first.
    matching = [r for r in records if r.get('projection') == projection and r.get('train') == train
                and isinstance(r.get('trials'), dict) and r['trials']]
    if not matching:
        return []
    selected, seen, signs = [], set(), set()
    latest = matching.pop()
    for row in [latest] + sorted(matching, key=lambda r: (r.get('parent') == parent, r['round']), reverse=True):
        trials = {}
        for key, trial in row['trials'].items():
            gain = trial.get('gain')
            signature = json.dumps(trial.get('spec', [row['round'], key]), sort_keys=True)
            success = gain is not None and gain > 0 and row['outcome'] != 'host_veto'
            if signature in seen or (row is not latest and success in signs):
                continue
            seen.add(signature)
            signs.add(success)
            trials[key] = trial
        if trials:
            selected.append(dict(round=row['round'], same_parent=row.get('parent') == parent,
                                 outcome=row['outcome'], selected=row.get('selected'), trials=trials))
    return sorted(selected, key=lambda r: r['round'])


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def compact(obj):
    if isinstance(obj, float):
        return float(f'{obj:.7g}')
    if isinstance(obj, list):
        return [compact(item) for item in obj]
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    return obj


def ask(rnd, phase, system, context, calls):
    observation = compact(dict(phase=phase, **context))
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': encode(observation)}]
    reply = rnd.model(messages, max_tokens=min(rnd.max_output_tokens, 320), temperature=0, enable_thinking=False)
    entry = dict(phase=phase, call_id=reply.call_id, observation=observation,
                 input_sha256=hashlib.sha256(encode(messages).encode()).hexdigest())
    calls.append(entry)
    usage = reply.response.get('usage')
    if isinstance(usage, dict):
        entry['tokens'] = {k: usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                           if type(usage.get(k)) is int}
    return reply.text


def parse(text):
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text[3:-3].removeprefix('json').strip()
    answer = json_value(text)
    if not isinstance(answer, dict) or not isinstance(answer.get('why'), str):
        raise ValueError('expected decision with reason')
    if not answer['why'].strip():
        raise ValueError('invalid reason')
    answer['why'] = answer['why'].strip()[:240]
    answer['why'].encode('utf-8')
    return answer

REVIEW = (
    '你有最终选择权。比较同父候选的公开验证主指标、薄弱切片、损失和训练成本。'
    'gain为相对P的绝对改善量，正值更好。仅能从eligible选择，P保留父模型。'
    '有可靠改善时选成本和风险合理的候选，不确定时可以保留P。'
    '只输出JSON {"pick":"候选编号","why":"40字内点出依据"}。loss是训练首末遍损失，不能当验证结果。'
)


def check_trials(model, answer):
    if set(answer) != {'why', 'trials'} or not isinstance(answer['trials'], list):
        raise ValueError('plan schema')
    trials = answer['trials']
    if len(trials) > 2:
        raise ValueError('too many trials')
    for i, spec in enumerate(trials):
        validate_spec(model, spec)
        if spec in trials[:i]:
            raise ValueError('duplicate')
    if sum(s['epochs'] for s in trials) > EPOCH_BUDGET:
        raise ValueError('epoch budget')


REFINE = (
    '若结果无法区分或全部退化，可替代pick追加一次从P开始的实验Z。'
    '此时只输出 {"refine":{"mode":"hard","epochs":1,"lr":0.001,"batch":64},"why":"要验证的改变"}。'
    '须遵守refine_space且配置与已试项不同。已有明确改善时优先直接选择。'
)


def experience(report):
    trials = {}
    for key, result in report['results'].items():
        trial = dict(spec=result['spec'], gain=result.get('gain'))
        if 'val' in result:
            trial['delta'] = slice_delta(report['parent_val'], result['val'])
        else:
            trial['error'] = result['error']
        trials[key] = trial
    return dict(round=report['round'], parent=report['parent_sha256'], selected=report['selected'],
                outcome=report['outcome'], trials=trials, train=report.get('train_sha256'),
                projection=report.get('validation_sha256'))


def remember(rnd, root, history):
    state = rnd.state_workspace(root / 'state')
    path = state / 'policy.json'
    by_round = {}
    if path.is_file() and path.stat().st_size <= 32768:
        try:
            doc = json_value(path.read_bytes())
            if doc['policy'] == VERSION and doc['dataset'] == rnd.dataset_key:
                for row in doc['recent']:
                    if (type(row['round']) is int and 0 < row['round'] < rnd.round_index
                            and isinstance(row['trials'], dict) and 'outcome' in row
                            and all(isinstance(t, dict) and 'spec' in t and
                                    type(t.get('gain')) in (float, int, type(None)) for t in row['trials'].values())):
                        encode(row)
                        by_round[row['round']] = row
        except (TypeError, ValueError, KeyError, RecursionError):
            by_round.clear()
    # Reconcile a stale, missing or partial workspace with the actual SDK history.
    for record in history[-9:]:
        cfg = record.get('configuration')
        if isinstance(cfg, dict) and cfg.get('policy') == VERSION and cfg.get('dataset') == rnd.dataset_key:
            try:
                if type(cfg['round']) is int and 0 < cfg['round'] < rnd.round_index:
                    by_round[cfg['round']] = experience(cfg)
            except (KeyError, TypeError, AttributeError, ValueError):
                continue
    return state, [by_round[i] for i in sorted(by_round)[-9:]]


def save(rnd, state, recent, report):
    memory = dict(policy=VERSION, dataset=rnd.dataset_key, recent=recent[-9:] + [experience(report)])
    (state / 'policy.json').write_text(encode(memory), encoding='utf-8')
    size = sum(p.stat().st_size for p in state.rglob('*') if p.is_file())
    if size <= min(rnd.limits.get(k, 512 * 1024**2) for k in ('state_bytes', 'state_upload_bytes_per_round')):
        rnd.save_state(state)
        return True
    return False

def check_review(model, answer, ctx):
    if set(answer) == {'refine', 'why'} and 'refine_space' in ctx:
        spec = answer['refine']
        validate_spec(model, spec)
        if spec['epochs'] > ctx['refine_space']['total_epochs']:
            raise ValueError('epoch budget')
        if any(r['spec'] == spec for r in ctx['results'].values()):
            raise ValueError('duplicate revision')
    elif set(answer) != {'pick', 'why'} or answer['pick'] not in ctx['eligible']:
        raise ValueError('ineligible selection')
