"""Fail-closed loading of one exported, matched tokenizer/predictor pair."""
import hashlib
import json
from pathlib import Path
import torch
from .tokenizer import DGDRTokenizer
from .etr import ErasureTokenRecoveryTransformer


# The compact cloud manifest names this exact release. Keep file identity
# checks here so deleting display-only hash fields cannot mix two tokenizers.
RELEASES = {
    "joint16_20260927": {
        "tokenizer": "c4bfe0b47ae2cdbbd1da33532f4583ade581e9378ad036d72e1436106bf56a5b",
        "etr": "2463af75fb4ab3f8015d9338d25d908c417c52f757eb0ed406e7d42fbea061b1",
    },
    "stagewise16_20260927": {
        "tokenizer": "23b2007f180bcd0d7f156bdbeaef79c50ee5d63f3797a98d78be48dd17f96a2d",
        "etr": "cad952fd7c27d48da78d567d5219b90a30bb6382d3c5b54412e101e407bad70e",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pair(tokenizer_path, etr_path, manifest):
    if manifest.get("format") != "robust_tokcom16_inference_v1":
        raise ValueError("Expected a ROBUST-TokCom 16x16 release manifest")
    if (manifest.get("grid"), manifest.get("codebook_size"), manifest.get("image_size")) != (16, 1024, 256):
        raise ValueError("This release supports only grid=16, K=1024 and image_size=256")
    release_id = manifest.get("release_id")
    if release_id is not None and release_id not in RELEASES:
        raise ValueError("Unknown release_id; use the manifest exported with your trained pair")
    for role, path in (("tokenizer", tokenizer_path), ("etr", etr_path)):
        expected = RELEASES[release_id][role] if release_id else manifest.get(role + "_sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError("A known release_id or a complete paired manifest is required")
        if sha256(path) != expected:
            raise ValueError(f"{role} checkpoint does not match the paired manifest")


def load_pair(tokenizer_path, etr_path, manifest_path, device="cuda:0"):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf8"))
    verify_pair(tokenizer_path, etr_path, manifest)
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
