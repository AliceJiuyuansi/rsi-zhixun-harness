"""Cross-round regression checks. No platform access or training data required."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from baselines.data import read_dataset, sha256
from baselines.model import Model
from contest_submission import Session
from training.replay_host import LocalRun
import decision
import drift


class SnapshotTest(unittest.TestCase):
    def test_b_prefix_only_dropped_for_oversized_split(self):
        with TemporaryDirectory() as tmp:
            state = Path(tmp)
            model = SimpleNamespace(meta=dict(profile='B', signal_v5=dict(anchor='a' * 64)))
            report = dict(round=1, parent_sha256='p', results={}, selected='P',
                          outcome='hold', cost_seconds=0)
            splits: list[dict] = []
            for name, n in (('train', 127040), ('validation', 2)):
                digest = report[name + '_sha256'] = sha256(name.encode())
                splits.append(dict(file=state / (name + '-projection.npz'), projected=True,
                                   sha256=digest, size=n * 100, new=np.zeros(n, bool),
                                   keys=np.arange(2 * n, dtype='u8').view('V16'), x=np.zeros((n, 2))))
            drift.save_projection(model, splits)
            self.assertLessEqual((state / 'train-projection.npz').stat().st_size, 4 * 1024**2)
            for split, hinted in zip(splits, (False, True)):
                with np.load(split['file'], allow_pickle=False) as f:
                    self.assertEqual('prefix' in f.files, hinted)
                    np.testing.assert_array_equal(f['keys'], split['keys'])
            digest = drift.projection_digest(state, report)
            self.assertTrue(digest)
            # The total upload budget may still require dropping the other hint.
            rnd = SimpleNamespace(dataset_key='B', limits={}, save_state=lambda path: None)
            self.assertTrue(decision.save(rnd, state, [], report))
            rnd.limits['state_bytes'] = sum(p.stat().st_size for p in state.iterdir()) - 1
            self.assertTrue(decision.save(rnd, state, [], report))
            with np.load(splits[1]['file'], allow_pickle=False) as f:
                self.assertNotIn('prefix', f.files)
            self.assertEqual(drift.projection_digest(state, report), digest)

    def test_c_cached_hold_repairs_missing_projection_before_append(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, val = root / 'train.jsonl', root / 'validation.jsonl'
            inputs = dict(flight_f64le=base64.b64encode(bytes(512 * 18 * 8)).decode(), sample_count=512)

            def append(path, number, target):
                with path.open('a') as stream:
                    print(json.dumps(dict(id=path.stem + str(number), inputs=inputs, answer=target)), file=stream)

            append(train, 1, 20)
            append(val, 1, 18)
            data = read_dataset(train, 'regression')
            model = Model('regression', data['paths'], [], data['x'], data['y'])
            model.meta['profile'] = 'C'
            model.params['b2'][:] = 10  # Ensure the initial readout beats the parent.
            checkpoint = root / 'checkpoint.npz'
            model.save(checkpoint)
            host = LocalRun(root, 'C', 'local', checkpoint, train, val)

            def step(action):
                return host.step(lambda frame: dict(choice=action))['configuration']

            def state() -> Path:
                path = host.state
                if not isinstance(path, Path):
                    raise AssertionError('expected an uploaded state')
                return path

            self.assertEqual(step('A7')['outcome'], 'adopt')
            (state() / 'validation-projection.npz').unlink()
            hold = step('A8')
            self.assertEqual(hold['allowed'], ['A8'])
            self.assertTrue((state() / 'validation-projection.npz').is_file())
            self.assertTrue(hold['projection_reset'])
            self.assertFalse(hold.get('reused_measurement'))
            self.assertEqual(hold['cache_hits'], 0)
            self.assertEqual((hold['new_train'], hold['new_validation']), (0, 0))
            for path in (train, val):
                append(path, 2, 17)
            update = step('A7')
            self.assertEqual(update['cache_hits'], 2)
            self.assertEqual((update['new_train'], update['new_validation']), (1, 1))
            self.assertEqual(update['results']['A7']['steps'], 1)
            self.assertEqual(update['outcome'], 'adopt')
            with patch.object(drift, 'splits', side_effect=AssertionError('unexpected rescan')):
                self.assertTrue(step('A8')['reused_measurement'])
            # A repair after a real update must also clear the surviving fresh mask and metrics.
            (state() / 'train-projection.npz').unlink()
            repaired = step('A8')
            receipt = json.loads((state() / 'measured.json').read_text())
            self.assertEqual((repaired['new_train'], repaired['new_validation'], receipt['new_train']), (0, 0, 0))
            self.assertEqual(receipt['metrics'], repaired['parent_metrics'])
            self.assertNotIn('fresh_n', receipt['metrics'])
            for name in ('train', 'validation'):
                with np.load(state() / (name + '-projection.npz'), allow_pickle=False) as f:
                    self.assertEqual(f['digest'].item(), repaired[name + '_sha256'])
                    self.assertFalse(f['new'].any())

    def observe(self, train='prior-t', val='prior-v', n=4, m=1, changes=('append', 'append'), last=4):
        sess = Session.__new__(Session)
        sess.parent = SimpleNamespace(meta={'profile': 'C'})
        sess.meta = sess.parent.meta
        sess.rnd = SimpleNamespace(round_index=5)
        sess.state = None
        sess.report = {}
        sess.recent = [dict(round=last, train='prior-t', projection='prior-v')]
        splits = tuple(dict(projected=True, previous_digest=digest, transition=kind,
                            new=np.ones(count, dtype=bool)) for digest, count, kind in
                       zip((train, val), (n, m), changes))
        with patch.object(drift, 'splits', return_value=splits):
            result = sess.read_splits(None)
        return tuple(int(x['new'].sum()) for x in result), sess.report.get('projection_reset', False)

    def test_aligned(self):
        self.assertEqual(self.observe(), ((4, 1), False))
        self.assertEqual(self.observe(changes=('same', 'same')), ((4, 1), False))

    def test_discard_both_masks_if_either_snapshot_is_missing_or_stale(self):
        for bad in (dict(val=None, m=0), dict(train='old'), dict(val='old'), dict(last=3),
                    dict(changes=('same', 'append')), dict(changes=('unknown', 'unknown')),
                    dict(m=0), dict(n=0)):
            with self.subTest(bad=bad):
                self.assertEqual(self.observe(**bad), ((0, 0), True))


if __name__ == '__main__':
    unittest.main()
