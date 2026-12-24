import pathlib
import pickle
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from common import save_rolling_checkpoint
from metrics_engine import select_metric_suite
from sandbox_eval import audit_pickle_file
from train_rl import build_rl_plan


class TestMlcraftWorkers(unittest.TestCase):
    def test_rolling_checkpoints_preserve_latest_and_best(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            for r in range(5):
                save_rolling_checkpoint(
                    d,
                    "run-1",
                    f"r{r:06d}",
                    f"weights-{r}".encode(),
                    {
                        "tag": "best_validation" if r == 2 else "rolling",
                        "paradigm": "supervised",
                        "modelId": "xgboost",
                        "globalStep": r * 100,
                        "flRound": r,
                        "epoch": r,
                        "cumulativeElapsedSecs": float(r * 60),
                    },
                    keep_rolling=2,
                )
            self.assertTrue((d / "latest.manifest.json").exists())
            self.assertTrue((d / "best_validation.manifest.json").exists())
            self.assertTrue((d / "r000002.ckpt").exists())
            self.assertTrue((d / "r000004.ckpt").exists())
            self.assertFalse((d / "r000000.ckpt").exists())

    def test_metric_selector_suppresses_accuracy_on_imbalanced_binary(self):
        suite = select_metric_suite("supervised", "binary_classification", minority_class_pct=4.5)
        self.assertEqual(suite.suiteKey, "binary_imbalanced")
        self.assertTrue(any(m.id == "accuracy" for m in suite.suppressed))
        self.assertTrue(all(m.id != "accuracy" for m in suite.primary))

    def test_pickle_static_auditor_flags_unsafe_global(self):
        with tempfile.TemporaryDirectory() as td:
            safe = pathlib.Path(td) / "safe.pkl"
            safe.write_bytes(pickle.dumps({"weights": [1, 2, 3]}))
            self.assertEqual(audit_pickle_file(safe).riskLevel, "low")

            # Raw protocol-0 stream referencing os.system (never executed!)
            unsafe = pathlib.Path(td) / "unsafe.pkl"
            unsafe.write_bytes(b"cos\nsystem\n(S'echo hi'\ntR.")
            rep = audit_pickle_file(unsafe)
            self.assertIn(rep.riskLevel, ("medium", "high", "critical"))
            self.assertTrue(rep.requiresJobObjectSandbox)
            self.assertGreaterEqual(len(rep.suspiciousFindings), 1)

    def test_rl_plan_uses_available_cpu_cores(self):
        plan = build_rl_plan("CartPole-v1", "ppo", utilization_pct=92)
        self.assertGreaterEqual(plan.numCpuEnvs, 1)
        self.assertTrue(plan.vecNormalize)


if __name__ == "__main__":
    unittest.main()
