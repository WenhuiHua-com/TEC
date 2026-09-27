"""Small CPU contract tests; these do not measure reconstruction quality."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from model.etr import ErasureTokenRecoveryTransformer
from model.load import RELEASES, verify_pair, sha256
from model.tokenizer import DGDRTokenizer
from train.joint import ImageList, export_pair, parameter_groups, parser
from train.objective import forward_losses, recover_assignments


class TinyTokenizer(DGDRTokenizer):
    grid, token_count, codebook_size, embed_dim = 4, 16, 7, 8

    def __init__(self):
        nn.Module.__init__(self)
        self.encoder = nn.Conv2d(3, 8, 1)
        self.proj = nn.Conv2d(8, 7, 1)
        self.embed = nn.Embedding(7, 8)
        self.decoder = nn.Sequential(nn.Conv2d(8, 3, 1), nn.Sigmoid())


def tiny_model():
    return ErasureTokenRecoveryTransformer(TinyTokenizer(), codebook_size=7, semantic_seq_len=16,
        embed_dim=32, depth=1, num_heads=4, decoder_embed_dim=32, decoder_depth=1, decoder_num_heads=4)


class TinyMetric(nn.Module):
    def forward(self, a, b, normalize):
        assert normalize
        return (a-b).square().mean((1, 2, 3))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_embedding_and_id_paths_agree(self):
        model = tiny_model().eval()
        ids = torch.randint(0, 7, (2, 16))
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, ::2] = True
        a = model.predict_missing_tokens(ids.masked_fill(mask, model.mask_token_label), mask)
        b = model.predict_from_token_embeddings(model.token_emb.word_embeddings(ids), mask)
        self.assertTrue(torch.equal(a, b))

    def test_unequal_masks_rejected(self):
        model = tiny_model()
        mask = torch.zeros(2, 16, dtype=torch.bool)
        mask[0, 0] = True
        with self.assertRaises(ValueError):
            model.predict_from_token_embeddings(torch.rand(2, 16, 32), mask)

    def test_exact_training_mask_count(self):
        model = tiny_model()
        for rate, expected in ((0.4, 103), (0.6, 154), (0.8, 205)):
            with patch("model.etr.np.random.choice", return_value=rate):
                self.assertEqual(model.sample_erasure_mask(2, 256, "cpu").sum(1).tolist(), [expected]*2)

    def test_receiver_gradients_reach_all_groups(self):
        model = tiny_model().train()
        groups = parameter_groups(model)
        mask = torch.zeros(2, 16, dtype=torch.bool)
        mask[:, ::2] = True
        losses = forward_losses(model, torch.rand(2, 3, 4, 4), TinyMetric(), mask)
        losses["receiver"].backward()
        for group in groups:
            grads = [p.grad for p in group["params"] if p.grad is not None]
            self.assertTrue(grads)
            norm = sum(float(g.abs().sum()) for g in grads)
            self.assertGreater(norm, 0)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        chosen = torch.where(mask, losses["predicted"], losses["ids"])
        self.assertTrue(torch.equal(losses["mixed"], F.one_hot(chosen, 7).float()))
        self.assertTrue(torch.equal(chosen[~mask], losses["ids"][~mask]))
        # Forward is a single VQ vector, not a probability-weighted mixture.
        self.assertTrue(torch.allclose(losses["mixed"] @ model.vqgan.embed.weight,
                                       model.vqgan.embed(chosen), atol=1e-6, rtol=0))

    def test_full_loss_optimizer_and_reload(self):
        model = tiny_model().train()
        optim = torch.optim.AdamW(parameter_groups(model), betas=(0.9, 0.95))
        before = model.vqgan.proj.weight.detach().clone()
        losses = forward_losses(model, torch.rand(2, 3, 4, 4), TinyMetric())
        self.assertTrue(torch.isfinite(losses["total"]))
        losses["total"].backward()
        optim.step()
        self.assertFalse(torch.equal(before, model.vqgan.proj.weight))
        replica = tiny_model()
        replica.load_state_dict(model.state_dict(), strict=True)
        self.assertTrue(all(torch.equal(v, replica.state_dict()[k]) for k, v in model.state_dict().items()))

    def test_exports_do_not_bundle_tokenizer_in_etr(self):
        model = tiny_model()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = export_pair(model, out, "probe")
            state = torch.load(out / "etr.pth", map_location="cpu")
            self.assertFalse(any(k.startswith("vqgan.") for k in state))
            self.assertEqual(manifest["tokenizer_sha256"], sha256(out / "tokenizer.pth"))
            self.assertEqual(manifest["etr_sha256"], sha256(out / "etr.pth"))

    def test_pair_release_and_legacy_forms(self):
        with tempfile.TemporaryDirectory() as tmp:
            t, e = Path(tmp) / "t", Path(tmp) / "e"
            t.write_bytes(b"tokenizer"); e.write_bytes(b"etr")
            manifest = dict(format="robust_tokcom16_inference_v1", grid=16, codebook_size=1024, image_size=256)
            legacy = dict(manifest, tokenizer_sha256=sha256(t), etr_sha256=sha256(e))
            verify_pair(t, e, legacy)
            with patch.dict("model.load.RELEASES", {"test": dict(tokenizer=sha256(t), etr=sha256(e))}):
                verify_pair(t, e, dict(manifest, release_id="test"))
                with self.assertRaises(ValueError):
                    verify_pair(e, t, dict(manifest, release_id="test"))
            with self.assertRaises(ValueError):
                verify_pair(t, e, dict(manifest, release_id="unknown"))
            with self.assertRaises(ValueError):
                verify_pair(t, e, dict(legacy, image_size=512))
            with self.assertRaises(ValueError):
                verify_pair(t, e, manifest)

    def test_named_stagewise_and_joint_pairs_do_not_mix(self):
        common = dict(format="robust_tokcom16_inference_v1", grid=16,
                      codebook_size=1024, image_size=256)
        for name in ("stagewise16_20260927", "joint16_20260927"):
            pair = RELEASES[name]
            manifest = dict(common, release_id=name)
            with patch("model.load.sha256", side_effect=[pair["tokenizer"], pair["etr"]]):
                verify_pair("tokenizer", "etr", manifest)
            other = RELEASES["joint16_20260927" if name.startswith("stagewise") else "stagewise16_20260927"]
            with patch("model.load.sha256", side_effect=[pair["tokenizer"], other["etr"]]):
                with self.assertRaises(ValueError):
                    verify_pair("tokenizer", "etr", manifest)

    def test_list_and_parser_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "a.png").touch()
            (p / "list.txt").write_text("a.png\n", encoding="utf8")
            self.assertEqual(len(ImageList(p / "list.txt", None, 1)), 1)
            with self.assertRaises(ValueError):
                ImageList(p / "list.txt", None, 2)
        args = parser().parse_args(["--tokenizer", "t", "--etr", "e", "--manifest", "p",
                                    "--image-list", "l", "--out", "o"])
        self.assertEqual((args.epochs, args.batch_size, args.accum, args.expected_images), (2, 2, 4, 50000))


if __name__ == "__main__":
    unittest.main()
