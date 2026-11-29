"""Verify current training arrivals against the previous selected checkpoint."""
from hashlib import sha256
import json
import time

import numpy as np


STATE = 'a23_inventory'


def proof(rows):
    return sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def detect(train, previous, rnd, run, parent):
    start = time.process_time()
    features = [sha256(np.asarray(x + 0., dtype='<f8').tobytes()).hexdigest() for x in train['x']]
    rows = {k: v + ':' + str(int(y)) for k, v, y in zip(train['ids'], features, train['y'], strict=True)}
    inventory = previous.get(STATE, {})
    prior = inventory.get('rows', {})
    status = 'initial_inventory' if rnd == 1 else 'unverified_history'
    if rnd == 1:
        prior = {}
    elif (run and inventory.get('run') == run and previous.get('dataset') == 'A' and
          previous.get('round') == rnd - 1 and inventory.get('parent') == parent and
          inventory.get('trusted') and inventory.get('sha') == proof(prior)):
        status = 'verified' if all(rows[k] == prior[k] for k in rows.keys() & prior.keys()) else 'id_conflict'
    added = np.array([status == 'verified' and k not in prior for k in train['ids']])
    held = np.array([int(v, 16) % 5 == 0 for v in features])
    seen = {**prior, **rows}
    state = dict(rows=seen, sha=proof(seen), trusted=status in ('verified','initial_inventory'), run=run)
    audit = dict(status=status, added=int(added.sum()), fitted=False, activated=False,
                 detection_cpu=time.process_time()-start)
    return state, added, held, audit



def inventory(train, previous, rnd, run, checkpoint):
    data = checkpoint.read_bytes()
    parent = 'sha256:' + sha256(data).hexdigest()
    state, added, _, audit = detect(train, previous, rnd, run, parent)
    audit.pop('fitted'); audit.pop('activated')
    audit.update(parent=parent, teacher_sha=parent, old_rows=len(added)-int(added.sum()),
                 new_ce_share=0., old_weight=1., new_weight=None, kd_rows=0, teacher_cpu=0.)
    return state, added, audit


def objective(x, added, teacher, audit):
    n = int(added.sum())
    if not n:
        return {}, None
    old = len(x)-n
    w = min(8., .35*old/(.65*n)) if old else 1.
    weights = np.where(added, w, 1.)
    audit.update(new_weight=w, new_ce_share=float(weights[added].sum()/weights.sum()))
    if not old:
        return {'sample_weight': weights}, None
    start = time.process_time()
    _, logits = teacher.forward(teacher.normalized(x[~added]))
    logits = np.ascontiguousarray(logits, dtype='<f8')
    logits.setflags(write=False)
    audit['old_logits_sha256'] = sha256(logits.tobytes()).hexdigest()
    audit['old_logits_shape'] = list(logits.shape)
    soft = np.exp((logits - logits.max(1, keepdims=True))/2.)
    targets = np.zeros((len(x), logits.shape[1]))
    targets[~added] = soft / soft.sum(1, keepdims=True)
    targets.setflags(write=False)
    audit.update(kd_rows=old, temperature=2., kd_lambda=.4, teacher_cpu=time.process_time()-start)
    return {'sample_weight': weights, 'old_teacher': targets}, logits
