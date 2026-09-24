"""CPU contract tests; no checkpoints or datasets are needed.

Run: python -m unittest test.test_recovery
Optional APIR_RECOVERY_PATH and APIR_BASELINE_PATH compare an archived version.
"""
import importlib.util
import os
from pathlib import Path
import unittest

import torch


def load_recovery(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RECOVERY_PATH = Path(os.environ.get(
    "APIR_RECOVERY_PATH", Path(__file__).resolve().parents[1] / "model/recovery.py"
))
recovery = load_recovery(RECOVERY_PATH, "recovery_under_test")


class RecordingETR:
    codebook_size = 7
    mask_token_label = 9

    def __init__(self):
        self.calls = []
        self.logits = []

    def predict_missing_tokens(self, indices, prediction_mask):
        self.calls.append((indices.clone(), prediction_mask.clone()))
        batch, length = indices.shape
        # Non-tied, changing logits that also depend on provisional context.
        x = torch.arange(batch * (length + 1) * self.codebook_size,
                         dtype=torch.float32).reshape(batch, length + 1, -1)
        logits = torch.sin(x * 0.61 + len(self.calls) * 0.83
                           + indices.sum().item() * 0.17)
        self.logits.append(logits.clone())
        return logits


class APIRTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[2, 9, 9, 1, 9, 9, 3, 9, 9, 9, 9, 9, 9]])
        self.erased = self.ids == 9
        self.count = int(self.erased.sum())

    def test_single_round_has_no_provisional_context(self):
        model = RecordingETR()
        recovery.recover_apir(model, self.ids, self.count, num_iter=1)
        self.assertTrue(torch.equal(model.calls[0][0], self.ids))
        self.assertTrue(torch.equal(model.calls[0][1], self.erased))

    def test_single_round_is_direct_map(self):
        model = RecordingETR()
        result = recovery.recover_apir(model, self.ids, self.count, num_iter=1)
        direct = model.logits[0][:, 1:, :].argmax(-1)
        expected = torch.where(self.erased, direct, self.ids)
        self.assertTrue(torch.equal(result, expected))

    def test_five_round_context_schedule_and_fixed_prediction_mask(self):
        model = RecordingETR()
        recovery.recover_apir(model, self.ids, self.count)
        counts = [int(((ids != 9) & self.erased).sum()) for ids, _ in model.calls]
        self.assertEqual(counts, [0, 4, 6, 8, 10])
        for _, mask in model.calls:
            self.assertTrue(torch.equal(mask, self.erased))

    def test_received_tokens_and_input_are_immutable(self):
        for rounds in (1, 2, 3, 5):
            with self.subTest(rounds=rounds):
                source = self.ids.clone()
                model = RecordingETR()
                result = recovery.recover_apir(model, source, self.count, rounds)
                self.assertTrue(torch.equal(source, self.ids))
                self.assertTrue(torch.equal(result[~self.erased], source[~self.erased]))
                for ids, _ in model.calls:
                    self.assertTrue(torch.equal(ids[~self.erased], source[~self.erased]))

    def test_no_erasure_skips_model(self):
        model = RecordingETR()
        ids = torch.tensor([[0, 1, 2, 3]])
        self.assertTrue(torch.equal(recovery.recover_apir(model, ids, 0), ids))
        self.assertEqual(len(model.calls), 0)

    def test_all_erased_and_single_erasure(self):
        for ids in (torch.full((1, 4), 9), torch.tensor([[1, 9, 2, 3]])):
            for rounds in (1, 5):
                with self.subTest(ids=ids.tolist(), rounds=rounds):
                    model = RecordingETR()
                    result = recovery.recover_apir(model, ids, int((ids == 9).sum()), rounds)
                    self.assertTrue(torch.equal(model.calls[0][0], ids))
                    self.assertTrue(bool(((result >= 0) & (result < 7)).all()))

    def test_geometric_fusion_matches_independent_probability_update(self):
        for eta in (0.3, 0.5, 0.7, 1.0):
            with self.subTest(eta=eta):
                model = RecordingETR()
                result = recovery.recover_apir(model, self.ids, self.count, 5,
                                               eta=eta, temperature=0.8)
                q = None
                for logits in model.logits:
                    r = torch.softmax(logits[:, 1:, :] / 0.8, -1)
                    q = r if q is None else q.pow(1 - eta) * r.pow(eta)
                    q = q / q.sum(-1, keepdim=True)
                expected = torch.where(self.erased, q.argmax(-1), self.ids)
                self.assertTrue(torch.equal(result, expected))

    def test_invalid_parameters_fail(self):
        for kwargs in ({"num_iter": 0}, {"eta": 0}, {"eta": 1.1}, {"temperature": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    recovery.recover_apir(RecordingETR(), self.ids, self.count, **kwargs)

    @unittest.skipUnless(os.environ.get("APIR_BASELINE_PATH"), "No archived baseline supplied")
    def test_multiround_bitwise_unchanged_from_archived_code(self):
        old = load_recovery(os.environ["APIR_BASELINE_PATH"], "recovery_baseline")
        for rounds in (2, 3, 5):
            for eta in (0.3, 0.5, 1.0):
                with self.subTest(rounds=rounds, eta=eta):
                    a, b = RecordingETR(), RecordingETR()
                    expected = old.recover_apir(a, self.ids, self.count, rounds, eta)
                    actual = recovery.recover_apir(b, self.ids, self.count, rounds, eta)
                    self.assertTrue(torch.equal(actual, expected))
                    for (ai, am), (bi, bm) in zip(a.calls, b.calls):
                        self.assertTrue(torch.equal(ai, bi))
                        self.assertTrue(torch.equal(am, bm))
                    self.assertEqual(len(a.calls), len(b.calls))


if __name__ == "__main__":
    unittest.main()
