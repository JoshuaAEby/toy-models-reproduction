"""Unit tests (stdlib unittest, no pytest needed):  python -m unittest discover -s tests -v
Run from the repo root with src on the path (uv run / the project venv installs the package)."""
from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from tms import analysis
from tms.config import RunConfig, parse_config
from tms.env import configure_process, environment_record, resolve_device
from tms.load import list_runs, load_run
from tms.model import ToyModel
from tms.runlog import Run
from tms.seeding import derive_seed, seed_everything
from tms.train import train
from tms.experiments import repro_n2_m1, repro_n20_m5


def make_model(S=4, n=5, m=2, seeds=None, density=0.3, init="xavier"):
    imp = (0.9 ** torch.arange(n, dtype=torch.float32))[None].repeat(S, 1)
    dens = torch.full((S, n), density)
    seeds = seeds if seeds is not None else list(range(S))
    return ToyModel(n, m, imp, dens, init=init, init_seeds=seeds)


class TestConfig(unittest.TestCase):
    def test_parse_and_roundtrip(self):
        cfg = parse_config(repro_n20_m5.Config, ["--steps", "7", "--sparsities", "0", "0.5", "--no-plot",
                                                 "--deterministic"])
        self.assertEqual(cfg.steps, 7)
        self.assertEqual(cfg.sparsities, (0.0, 0.5))
        self.assertFalse(cfg.plot)
        self.assertTrue(cfg.deterministic)
        d = json.loads(json.dumps(cfg.to_dict()))
        self.assertEqual(repro_n20_m5.Config.from_dict(d).steps, 7)

    def test_defaults_match_notebook(self):
        c = RunConfig()
        self.assertEqual((c.lr, c.batch_size, c.steps, c.weight_decay), (1e-3, 1024, 10_000, 0.01))


class TestDevice(unittest.TestCase):
    def test_cuda_device_always_has_index(self):
        # torch.cuda.set_device rejects a bare "cuda" device. Needs no GPU: only device objects are made.
        with mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), torch.device("cuda", 0))
        self.assertEqual(resolve_device("cuda"), torch.device("cuda", 0))
        self.assertEqual(resolve_device("cuda:1"), torch.device("cuda", 1))

    def test_cpu(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), torch.device("cpu"))
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))


class TestSeeding(unittest.TestCase):
    def test_derive_seed_stable(self):
        self.assertEqual(derive_seed(0, 2, 3), derive_seed(0, 2, 3))
        self.assertNotEqual(derive_seed(0, 2, 3), derive_seed(0, 3, 2))
        self.assertLess(derive_seed(1, 2), 2**63)

    def test_training_reproducible(self):
        cfg = RunConfig(steps=50, batch_size=64, deterministic=True)
        out = []
        for _ in range(2):
            seed_everything(cfg.seed, True)
            m = make_model()
            train(m, cfg)
            out.append(m.W.detach().clone())
        seed_everything(0, False)
        self.assertTrue(torch.equal(out[0], out[1]))


class TestModel(unittest.TestCase):
    def test_init_independent_of_batch_layout(self):
        a = make_model(S=1, seeds=[123])
        b = make_model(S=5, seeds=[7, 8, 123, 9, 10])
        self.assertTrue(torch.equal(a.W[0], b.W[2]))

    def test_notebook_init_std_depends_on_S(self):
        m = make_model(S=2000, n=2, m=1, init="notebook")
        expected = math.sqrt(2 / (1 * (2 + 2000)))
        self.assertAlmostEqual(m.W.std().item(), expected, delta=0.1 * expected)

    def test_instances_do_not_share_gradients(self):
        m = make_model(S=3)
        g = torch.Generator().manual_seed(0)
        x = m.sample(32, g)
        m.loss_per_instance(x, m(x))[0].backward()
        self.assertTrue(m.W.grad[0].abs().sum() > 0)
        self.assertEqual(m.W.grad[1:].abs().sum().item(), 0.0)
        self.assertEqual(m.b.grad[1:].abs().sum().item(), 0.0)

    def test_sample_density(self):
        m = make_model(S=2, n=3, density=0.2)
        x = m.sample(20000, torch.Generator().manual_seed(1))
        self.assertAlmostEqual((x > 0).float().mean().item(), 0.2, delta=0.01)
        self.assertLessEqual(x.max().item(), 1.0)

    def test_eval_loss_matches_training_loss(self):
        m = make_model(S=3)
        u, v = torch.rand(256, 5), torch.rand(256, 5)
        x = torch.where(v[None] <= m.density[:, None, :], u[None], torch.zeros(()))
        ref = m.loss_per_instance(x, m(x))
        self.assertTrue(torch.allclose(m.eval_loss(u, v, chunk=2), ref, atol=1e-6))


class TestAnalysis(unittest.TestCase):
    def test_superposition_score(self):
        W = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]])   # f0, f2 antipodal; f1 orthogonal
        s = analysis.superposition_score(W)[0]
        self.assertAlmostEqual(s[0].item(), 1.0, places=5)
        self.assertAlmostEqual(s[1].item(), 0.0, places=5)

    def test_n2m1_regions(self):
        W = torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]], [[1.0], [-0.9]], [[1.0], [0.9]]])
        self.assertEqual(analysis.n2m1_region(W), ["not_learned", "dedicated", "superposition", "other"])


class TestRunFolder(unittest.TestCase):
    def setUp(self):
        configure_process()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_writes_and_loads(self):
        cfg = RunConfig(exp="t", name="unit", runs_root=self.tmp.name, steps=20, batch_size=32, log_every=10)
        with Run(cfg, torch.device("cpu"), {"seed": 0}) as run:
            m = make_model()
            res = train(m, cfg, run)
            run.write_jsonl("instances.jsonl", [{"instance": s, "eval_loss": res["eval_loss"][s]} for s in range(4)])
            run.save_weights(W=m.W, b=m.b)
        for f in ["config.json", "env_start.json", "env_end.json", "metrics.jsonl", "instances.jsonl",
                  "weights.pt", "summary.json"]:
            self.assertTrue((run.dir / f).exists(), f)
        r = list_runs(self.tmp.name, exp="t", status="ok")[0]
        self.assertEqual(r.config["steps"], 20)
        self.assertEqual(len(r.metrics(kind="train")), 2)
        self.assertEqual(r.column("eval_loss").shape, (4,))
        self.assertEqual(tuple(r.weights()["W"].shape), (4, 5, 2))
        for k in ["hostname", "torch", "git", "nvidia_smi", "precision", "torch_device"]:
            self.assertIn(k, r.env)
        self.assertIsNotNone(r.summary["end_utc"])
        r.describe()

    def test_failed_run_is_marked(self):
        cfg = RunConfig(exp="t", runs_root=self.tmp.name)
        with self.assertRaises(ValueError):
            with Run(cfg, torch.device("cpu")):
                raise ValueError("boom")
        r = list_runs(self.tmp.name, exp="t")[0]
        self.assertEqual(r.summary["status"], "failed")
        self.assertIn("boom", r.summary["error"])

    def test_environment_record_without_gpu(self):
        rec = environment_record(torch.device("cpu"))
        self.assertFalse(rec["precision"]["cuda_matmul_allow_tf32"])
        self.assertEqual(rec["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")


class TestExperimentsSmoke(unittest.TestCase):
    """Tiny end-to-end runs of both scripts (seconds on CPU); they check plumbing, not physics."""

    def test_scripts_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            repro_n20_m5.main(["--runs-root", tmp, "--steps", "30", "--batch-size", "64", "--log-every", "10",
                               "--no-plot", "--device", "cpu"])
            repro_n2_m1.main(["--runs-root", tmp, "--steps", "30", "--batch-size", "64", "--n-importance", "3",
                              "--n-density", "3", "--n-seeds", "2", "--log-every", "10", "--no-plot",
                              "--device", "cpu"])
            runs = list_runs(tmp, status="ok")
            self.assertEqual(len(runs), 2)
            grid = runs[0].json("grid.json") if runs[0].config["exp"] == "repro-n2-m1" else runs[1].json("grid.json")
            self.assertEqual(len(grid["majority_region"]), 3)


if __name__ == "__main__":
    unittest.main()
