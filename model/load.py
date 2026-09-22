"""Fail-closed loading of one exported, matched tokenizer/predictor pair."""
import hashlib
import json
from pathlib import Path
import torch
from .tokenizer import DGDRTokenizer
from .etr import ErasureTokenRecoveryTransformer


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pair(tokenizer_path, etr_path, manifest_path, device="cuda:0"):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf8"))
    if manifest.get("format") != "robust_tokcom16_inference_v1":
        raise ValueError("Expected a ROBUST-TokCom 16x16 release manifest")
    if (manifest.get("grid"), manifest.get("codebook_size")) != (16, 1024):
        raise ValueError("This release supports only grid=16 and K=1024")
    for role, path in (("tokenizer", tokenizer_path), ("etr", etr_path)):
        if sha256(path) != manifest[role + "_sha256"]:
            raise ValueError(f"{role} checkpoint does not match the paired manifest")
    # Only load trusted release files. Hash validation checks pair identity,
    # not trust in an arbitrary manifest downloaded from a third party.
    tokenizer = DGDRTokenizer()
    tokenizer.load_state_dict(torch.load(tokenizer_path, map_location="cpu"), strict=True)
    # The predictor deliberately does not own a tokenizer. Its weights cannot
    # overwrite the separately loaded semantic codec.
    predictor = ErasureTokenRecoveryTransformer(tokenizer=None)
    state = torch.load(etr_path, map_location="cpu")
    if any(key.startswith("vqgan.") for key in state):
        raise ValueError("ETR checkpoint must not contain tokenizer parameters")
    predictor.load_state_dict(state, strict=True)
    return (tokenizer.to(device).eval().requires_grad_(False),
            predictor.to(device).eval().requires_grad_(False), manifest)
