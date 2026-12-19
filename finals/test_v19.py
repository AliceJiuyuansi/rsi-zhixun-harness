"""Flight time structure, policy contract and guards."""
import json
import unittest
from test_v13 import selector, np
import c_inverse
import routing
from variants.lora_ver23.src import signals


class TestRouting(unittest.TestCase):
    def test_motion(self):
        x = np.random.default_rng(19).uniform(.9, 1.1, (512,18))
        x[:, :4] *= [20000, .6, 70, 460]
        a, b = [c_inverse.features(u, None) for u in (x, x[::-1])]
        self.assertEqual(len(a), signals.WIDTH["C"])
        np.testing.assert_allclose(a[:63], b[:63], atol=1.e-9)
        self.assertGreater(np.linalg.norm(a[63:]-b[63:]), .001)
        self.assertFalse(c_inverse.features(np.tile(x[0], (512, 1)), None)[63:].any())

    def test_policies(self):
        risk = np.array([-15., -3., 0., 7.])
        np.testing.assert_allclose(routing.gate(risk, "hard"), [0,0,0,1])
        np.testing.assert_allclose(routing.gate(risk, "hybrid"), [0,.35,.5,1])
        obs = dict(route=True, signal="init", task="C", val=1., choices=dict(signals.PLANS["C"], A8=None))
        msg, = selector.transfer_messages(obs)
        self.assertEqual(set(json.loads(msg["content"])["choices"]), {"thermal","fusion","hard","cautious","hold"})
        obs.update(signal="update", choices=dict(A6={}, A8=None))
        self.assertEqual(selector.names(obs)["A6"], "glide")
        self.assertRaises(ValueError, routing.calibrate, {}, {})
        self.assertRaises(ValueError, routing.fit_response, {}, {})


if __name__ == "__main__":
    unittest.main()
