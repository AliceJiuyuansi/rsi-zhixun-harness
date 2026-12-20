"""Check IMS fit-only prototypes and projection bookkeeping."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from b_sample_v37 import sample
from evidence import TrainingSplit


def rows(n):
    a = np.arange(n)
    return TrainingSplit(
        x=np.random.default_rng(37).uniform(.05, 5., (n, 136)),
        y=(n-a).astype(float), ids=[str(i) for i in a],
        keys=[int(i).to_bytes(16, "big") for i in a],
        sha256="complete", file=Path("unused"), new=a % 3 == 0,
        cohort=a // 100, projected=False)


class BearingSampling(unittest.TestCase):
    def test_prefix_and_tail(self):
        for n in (60, 108, 1751, 1766, 2156):
            tr = rows(n)
            chosen = sample(tr)
            ix = np.array(list(map(int, chosen["ids"])))
            count, cut = n//3, 4*n//5
            self.assertEqual(chosen["sampling"], {
                "method": "health_medoid", "total": n,
                "selected": count, "prefix": 4*count//5})
            self.assertEqual(len(ix), count)
            self.assertTrue((np.diff(ix) > 0).all())
            self.assertEqual(sum(ix < cut), 4*count//5)
            self.assertTrue({0, cut-1, cut, n-1} <= set(ix))
            for k in ("x", "y", "cohort", "new"):
                np.testing.assert_array_equal(chosen[k], tr[k][ix])
            self.assertEqual(chosen["keys"], [tr["keys"][i] for i in ix])
            self.assertEqual(chosen["sha256"], "complete")
            self.assertNotIn("file", chosen)
            self.assertEqual(tr["file"], Path("unused"))
            self.assertEqual(len(tr["x"]), n)
            self.assertFalse(np.shares_memory(tr["x"], chosen["x"]))

    def test_probe_has_no_tail_information(self):
        tr = rows(210)
        before = sample(tr)
        tr["x"][168:] *= 987.
        tr["y"][182] = 1.e8
        tr["y"][183] = 0.
        after = sample(tr)
        self.assertEqual(before["ids"][:56], after["ids"][:56])
        self.assertTrue({"182", "183"} <= set(after["ids"]))
        self.assertEqual(len(set(after["ids"])), 70)

    def test_health_medoid(self):
        tr = rows(150)
        tr["x"][:] = 1.
        tr["x"][3:6, 2] = np.exp([2., 4., 1.])
        self.assertEqual(sample(tr)["ids"][1], "3")
        tr["x"][3:6, 2] = np.exp([1., 2., 4.])
        self.assertEqual(sample(tr)["ids"][1], "4")

    def test_small_or_invalid_split(self):
        a = rows(5)
        self.assertEqual(sample(a)["ids"], a["ids"])
        with self.assertRaises(ValueError):
            sample(dict(a))
        with self.assertRaises(ValueError):
            sample(TrainingSplit(a, projected=True))
        with self.assertRaises(ValueError):
            sample(TrainingSplit(a, x=a["x"][:, :8]))


if __name__ == "__main__":
    unittest.main()
