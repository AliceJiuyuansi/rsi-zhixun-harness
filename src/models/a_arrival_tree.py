"""Serving expert for verified A arrivals. Base-model selection stays independent."""
from hashlib import sha256
import json
import time

import numpy as np

KEY = 'arrival_tree_v1'
STATE = 'arrival_tree_inventory'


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


def fit(x, y, classes, depth=0):
    counts = np.bincount(y, minlength=classes)
    leaf = {'p': (counts / len(y)).tolist()}
    if depth == 3 or len(y) < 8 or np.count_nonzero(counts) < 2:
        return leaf
    # Three candidate cuts per raw feature. Score all features together.
    thresholds = np.quantile(x, [.25, .5, .75], axis=0)
    best = (float(counts @ counts)/len(y), None, None)
    for cuts in thresholds:
        left = x <= cuts
        left_n = left.sum(0)
        right_n = len(y) - left_n
        parts = np.stack([left[y == c].sum(0) for c in range(classes)])
        gains = (parts**2).sum(0)/np.maximum(left_n,1) + ((counts[:,None]-parts)**2).sum(0)/np.maximum(right_n,1)
        gains[(left_n<4)|(right_n<4)] = -np.inf
        i = int(gains.argmax())
        if gains[i] > best[0] + 1e-12:
            best = (float(gains[i]), i, float(cuts[i]))
    _, i, cut = best
    if i is None:
        return leaf
    mask = x[:,i] <= cut
    return dict(feature=i, cut=cut, left=fit(x[mask],y[mask],classes,depth+1),
                right=fit(x[~mask],y[~mask],classes,depth+1))


def combine(raw, x, tree):
    if tree is None:
        return raw
    out = raw.copy()
    for i, row in enumerate(x):
        node = tree
        while 'feature' in node:
            node = node['left'] if row[node['feature']] <= node['cut'] else node['right']
        if max(node['p']) >= .875:
            out[i] = .25 * raw[i] + .75 * np.asarray(node['p'])
    return out


def update(result, train, added, held, audit, promoted):
    from vendor.contest_baselines.model import Model, checkpoint_digest
    start = time.process_time()
    use, check = added & ~held, added & held
    audit.update(fit_rows=int(use.sum()), hold_rows=int(check.sum()), old_rows=int((~added).sum()),
                 fit_ids_sha=proof([k for k,b in zip(train['ids'],use) if b]))
    if use.sum()<4 or not check.any():
        return
    model = Model.load(result.checkpoint)
    x, y = train['x'], train['y']
    tree = fit(x[use], y[use], len(model.meta['classes']))
    raw = model.predict(x)
    old = combine(raw, x, model.meta.get(KEY)).argmax(1)
    new = combine(raw, x, tree).argmax(1)
    bare = raw.argmax(1)
    protected = (~added) & ((old==y)|(bare==y))
    wins = int((new[check]==y[check]).sum())
    incumbent = int((old[check]==y[check]).sum())
    anchor = int((bare[check]==y[check]).sum())
    damage = int(((new!=y) & protected).sum())
    audit.update(fitted=True, tree_sha=proof(tree), incumbent_correct=incumbent, anchor_correct=anchor,
                 tree_correct=wins, old_new_errors=damage, base_promoted=promoted)
    if promoted and wins > max(incumbent,anchor) and damage==0:
        model.meta[KEY] = tree
        target = result.checkpoint.with_suffix('.tree.npz')
        model.save(target)
        target.replace(result.checkpoint)
        result.checkpoint_sha = checkpoint_digest(result.checkpoint)
        audit['activated'] = True
    result.config['component_cpu_seconds']['arrival_tree_fit_check'] = time.process_time()-start
    path = result.out_dir/'training.json'
    report = json.loads(path.read_text())
    report.update(checkpoint_sha256=result.checkpoint_sha,arrival_tree=audit,
                  component_cpu_seconds=result.config['component_cpu_seconds'])
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
