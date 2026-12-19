"""CPU-only integration tests; use unittest without extra test dependencies."""

import contextlib
import io
import random
import tempfile
import unittest
from pathlib import Path

from app.anm import ANM
from app.cli import main


class ANMIntegrationTests(unittest.TestCase):
    def test_distribution_and_seed(self):
        model = ANM()
        p = model.probabilities(["once", "upon"])
        self.assertAlmostEqual(sum(p.values()), 1.0)
        self.assertNotIn("<unk>", p)
        self.assertTrue(all(v > 0 for v in p.values()))
        a = model.generate("once upon", 10, 42)
        self.assertEqual(a, model.generate("once upon", 10, 42))
        self.assertEqual(len(a.split()), 12)
        self.assertEqual(model.model.evictions, 0)

    def test_learning_and_checkpoint(self):
        model = ANM()
        before = model.probabilities(["golden", "key"])
        for _ in range(12):
            model.learn("golden key dragon")
        self.assertIn("dragon", model.probabilities(["golden", "key"]))
        self.assertGreater(model.probabilities(["golden", "key"])["dragon"], before.get("dragon", 0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            model.save(path)
            restored = ANM.load(path)
            self.assertEqual(model.model.memory_entries(), restored.model.memory_entries())
            self.assertEqual(model.model.evictions, restored.model.evictions)
            self.assertEqual(model.model.alpha, restored.model.alpha)
            for context in [[], ["golden", "key"], ["dragon"], ["unknown", "words"]]:
                a, b = model.probabilities(context), restored.probabilities(context)
                self.assertEqual(a.keys(), b.keys())
                for word in a:
                    self.assertAlmostEqual(a[word], b[word], places=12)
            self.assertEqual(model.generate("golden key", 20, 123), restored.generate("golden key", 20, 123))
            model.learn("golden key dragon")
            restored.learn("golden key dragon")
            self.assertEqual(model.probabilities(["golden", "key"]), restored.probabilities(["golden", "key"]))

    def test_eviction_under_budget(self):
        vocab = ["word" + chr(97 + i//26) + chr(97 + i%26) for i in range(80)]
        rng = random.Random(42)
        model = ANM([vocab], budget=2048)
        for _ in range(120):
            model.learn_tokens([rng.choice(vocab) for _ in range(80)])
            self.assertLessEqual(model.model.memory_entries(), 2048)
        self.assertGreater(model.model.evictions, 0)
        self.assertAlmostEqual(sum(model.probabilities(vocab[:2]).values()), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"state.json"
            model.save(path)
            restored = ANM.load(path)
            self.assertEqual(model.model.memory_entries(), restored.model.memory_entries())
            self.assertEqual(model.model.evictions, restored.model.evictions)
            self.assertEqual(model.generate("wordaa wordab", 20, 1), restored.generate("wordaa wordab", 20, 1))

    def test_legacy_cli_unchanged(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["generate", "--prompt", "once upon", "--length", "10", "--seed", "42"])
        self.assertIn("once upon once across exploring days return playing under belonged inside after",
                      output.getvalue())

    def test_new_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["generate", "--model", "anm", "--prompt", "once upon", "--length", "3", "--seed", "42"])
        self.assertIn("Generated story:", out.getvalue())
        self.assertEqual(len(out.getvalue().strip().splitlines()[-1].split()), 5)

    def test_generated_tokens_not_learned(self):
        model = ANM()
        total = model.model.unigram_total
        model.generate("once upon", 20, 1)
        self.assertEqual(model.model.unigram_total, total)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            ANM(budget=10)


if __name__ == "__main__":
    unittest.main()
