"""Check separation of cold, frozen and incremental estimates, and the SDK call contract."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent/"src"))
import adaptation
import drift
from evidence import TrainingSplit
import selector


class TestConsensus(unittest.TestCase):
    def setUp(self):
        self.head = dict(max_rul=90., healthy_q98=82., transfer=9, consensus=True)

    def test_disagreement_and_independent_queries(self):
        p = np.array([66., 66., 66., 66., 15.])
        sig = np.array([-.02, -.02, -.02, .05, -.02])
        t = np.array([69., 62., 72., 70., 20.])
        prior = np.array([46., 44., 30., 35., 5.])
        y = adaptation.cold_consensus(self.head, p, sig, t, prior)
        np.testing.assert_allclose(y, [59., 70., 54.8, 66., 15.])
        for i in range(len(p)):
            np.testing.assert_allclose(y[i:i+1], adaptation.cold_consensus(
                self.head, *[v[i:i+1] for v in (p, sig, t, prior)]))

    def test_calibration_never_uses_cold_column(self):
        z = np.tile([66., -.01, 59.], (4, 1))
        tr = TrainingSplit(projected=True, sha256="new", x=z, y=np.array([62., 59., 56., 53.]),
                           new=np.ones(4, bool))
        h = self.head
        self.assertEqual(adaptation.summary(h, tr)["residual"], -8.5)
        np.testing.assert_equal(adaptation.predict("C", h, z), 59.)
        adaptation.calibrate("C", h, tr, drift.ADAPT["C"]["A7"])
        prior = dict(h, bank=[h["bank"][0].copy()])
        prior["bank"][0].pop("downstream")
        x = np.array([[66., -.01, 88.], [66., -.022, 88.], [66., .002, 88.], [0., -.022, 88.]])
        base = adaptation.predict("C", prior, x)
        y = adaptation.predict("C", h, x)
        np.testing.assert_allclose(y, adaptation.predict("C", h, x[:, :2]))
        np.testing.assert_allclose(y[[0, 2, 3]], base[[0, 2, 3]])
        self.assertTrue(0 < base[1]-y[1] <= 8.1+1e-9)
        self.assertTrue((y >= 0).all())

    def test_reject_wrong_cache_width(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"projection.npz"
            np.savez(path, anchor="a", keys=np.array([b"x"], "V16"), values=np.zeros((1, 3)),
                     new=np.ones(1, bool), digest="d")
            self.assertEqual(drift._lookup(path, "a")[0], {})
            self.assertEqual(len(drift._lookup(path, "a", 3)[0]), 1)

    def test_retry_prompt_contains_evidence_and_legal_methods_only(self):
        obs = dict(task="C", signal="update", choices={"A0": drift.ADAPT["C"]["A0"], "A8": None},
                   failed=["A7"], train_error=[-6.39874, .75], cohort=[66.12, 8., -.02246, .0016])
        import json
        payload = json.loads(selector.transfer_messages(obs)[1]["content"])
        self.assertEqual(payload["真减估,高估率"], [-6.4, .75])
        self.assertEqual(payload["choices"], {"shift": .45, "hold": None})
        self.assertTrue(payload["retry"])
        self.assertNotIn("envelope", selector.dump(selector.transfer_messages(obs)))
        self.assertEqual(obs["train_error"][0], -6.39874)

    def test_required_model_call_and_no_retry(self):
        obs = dict(task="C", signal="hold", choices={"A8": None}, round=2, val=5.)
        queries, calls = [], []
        def model(msg, **kwargs):
            queries.append(msg)
            return SimpleNamespace(call_id="only", text='{"choice":"hold"}', response={})
        rnd = SimpleNamespace(model=model, max_output_tokens=40)
        self.assertEqual(selector.choose(rnd, obs, calls), ("A8", None))
        self.assertEqual(len(queries), 1)
        self.assertEqual(calls[0]["call_id"], "only")
        def failure(*args, **kwargs):
            queries.append(None)
            raise RuntimeError("unknown outcome")
        rnd.model = failure
        with self.assertRaises(RuntimeError):
            selector.choose(rnd, obs, calls)
        self.assertEqual((len(queries), len(calls)), (2, 1))


if __name__ == "__main__":
    unittest.main()
