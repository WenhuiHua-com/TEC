"""Joint fine-tuning; no clean anchor and no APIR unrolling during training."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model.load import load_pair, sha256
from .objective import forward_losses


class ImageList(Dataset):
    def __init__(self, manifest, transform, expected_images):
        self.paths = [Path(s.strip()).expanduser() for s in manifest.read_text(encoding="utf8").splitlines() if s.strip()]
        self.paths = [p.resolve() if p.is_absolute() else (manifest.parent / p).resolve() for p in self.paths]
        if len(self.paths) != expected_images or len(set(self.paths)) != len(self.paths):
            raise ValueError("Image list must contain the expected number of unique paths")
        if any(not p.is_file() for p in self.paths):
            raise FileNotFoundError("Image list contains missing files")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            return self.transform(im.convert("RGB"))


def parameter_groups(model):
    source = model.vqgan
    groups = [
        ("etr", [p for n, p in model.named_parameters() if not n.startswith("vqgan.")], 2.5e-5, 0.05),
        ("encoder", source.encoder.parameters(), 1e-7, 0.0),
        ("quantizer", list(source.proj.parameters()) + list(source.embed.parameters()), 1e-7, 0.0),
        ("decoder", source.decoder.parameters(), 1e-8, 0.0),
    ]
    result = [dict(name=n, params=[p for p in ps if p.requires_grad], lr=lr, weight_decay=wd)
              for n, ps, lr, wd in groups]
    params = [p for g in result for p in g["params"]]
    if any(not g["params"] for g in result) or len({id(p) for p in params}) != len(params):
        raise RuntimeError("Missing or overlapping joint parameter groups")
    if {id(p) for p in params} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Unassigned trainable parameters")
    return result


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def export_pair(model, out, training):
    tokenizer_path, etr_path = out / "tokenizer.pth", out / "etr.pth"
    torch.save({k: v.detach().cpu() for k, v in model.vqgan.state_dict().items()}, tokenizer_path)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("vqgan.")}, etr_path)
    manifest = dict(format="robust_tokcom16_inference_v1", grid=16, codebook_size=1024,
                    image_size=256, training=training, tokenizer_sha256=sha256(tokenizer_path),
                    etr_sha256=sha256(etr_path))
    write_json(out / "pair.json", manifest)
    return manifest


def audit(model, images, metric, groups):
    """Check the real batch before training or exporting an audit receipt."""
    model.eval()
    with torch.no_grad():
        ids = model.vqgan.encode_indices(images)
        erased = model.sample_erasure_mask(*ids.shape, images.device)
        direct = model.predict_missing_tokens(ids.masked_fill(erased, model.mask_token_label), erased)
        embedded = model.predict_from_token_embeddings(model.token_emb.word_embeddings(ids), erased)
        if not torch.allclose(direct, embedded, atol=1e-6, rtol=1e-6):
            raise RuntimeError("Training/inference logits mismatch")
        logits_error = float((direct - embedded).abs().max())
    model.train()
    model.zero_grad(set_to_none=True)
    losses = forward_losses(model, images, metric, erased)
    if not bool(torch.isfinite(losses["total"])):
        raise FloatingPointError("Non-finite audit loss")
    losses["receiver"].backward()
    norms = {}
    for group in groups:
        grads = [p.grad.detach().norm() for p in group["params"] if p.grad is not None]
        norms[group["name"]] = float(torch.stack(grads).norm()) if grads else 0.0
    if not all(math.isfinite(n) and n > 0 for n in norms.values()):
        raise RuntimeError("Receiver gradients did not reach all four groups: " + str(norms))
    chosen = torch.where(erased, losses["predicted"], losses["ids"])
    one_hot = torch.nn.functional.one_hot(chosen, model.codebook_size).to(losses["mixed"].dtype)
    if not torch.allclose(losses["mixed"].detach(), one_hot, atol=1e-6, rtol=0):
        raise RuntimeError("Recovery forward is not discrete")
    with torch.no_grad():
        reconstructed = model.vqgan.decode_indices(chosen).clamp(0, 1)
        rec_error = float((reconstructed - losses["recovery"].detach()).abs().max())
    if rec_error > 1e-4:
        raise RuntimeError("Hard-index reconstruction mismatch")
    model.zero_grad(set_to_none=True)
    return dict(status="passed", gradient_norms=norms, logits_max_error=logits_error,
                reconstruction_max_error=rec_error)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--etr", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--image-list", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expected-images", type=int, default=50000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-steps", type=int, default=0, help="Bounded smoke run; not a paper result")
    p.add_argument("--audit-only", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if min(args.epochs, args.batch_size, args.accum, args.expected_images) < 1 or min(args.workers, args.max_steps) < 0:
        raise ValueError("Invalid training budget")
    # Import heavyweight training-only dependencies after --help parsing.
    import lpips
    from torchvision import transforms

    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    transform = transforms.Compose([transforms.RandomResizedCrop(256, scale=(0.2, 1.0)),
                                    transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    data = ImageList(args.image_list.resolve(), transform, args.expected_images)
    source, model, initial_manifest = load_pair(args.tokenizer, args.etr, args.manifest, args.device)
    source.requires_grad_(True)
    model.requires_grad_(True)
    model.pos_embed.requires_grad_(False)
    model.decoder_pos_embed.requires_grad_(False)
    # Attach only after strict, independent loading; ETR never overwrites source weights.
    model.vqgan = source
    model.train()
    groups = parameter_groups(model)
    metric = lpips.LPIPS(net="alex").to(args.device).eval().requires_grad_(False)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=str(args.device).startswith("cuda"), drop_last=False)
    expected_steps = math.ceil(len(loader) / args.accum) * args.epochs
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = dict(initial_pair=initial_manifest, image_list_sha256=sha256(args.image_list),
                    images=len(data), epochs=args.epochs, batch_size=args.batch_size, accumulation=args.accum,
                    expected_steps=expected_steps, erasure_rates=[0.4, 0.6, 0.8], gumbel_temperature=0.9,
                    source=dict(l1=1.0, lpips_alex=0.5, gcr=0.1, cdp_raw=5e-4),
                    receiver=dict(l1=1.0, lpips_alex=0.5, token_ce=1.0),
                    learning_rates={g["name"]: g["lr"] for g in groups},
                    weight_decay={g["name"]: g["weight_decay"] for g in groups},
                    adamw_betas=[0.9, 0.95], clip_grad_norm=3.0, seed=0,
                    tf32_matmul=False, clean_anchor=False, apir_training=False, recovery_training_rounds=1)
    write_json(args.out / "protocol.json", protocol)
    if args.audit_only:
        report = audit(model, next(iter(loader)).to(args.device), metric, groups)
        write_json(args.out / "audit.json", report)
        print(json.dumps(report), flush=True)
        return

    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    names = ("total", "source", "receiver", "clean_distortion", "recovery_distortion", "token_ce", "gcr", "cdp_raw")
    step = seen = 0
    started = time.time()
    for epoch in range(args.epochs):
        epoch_seen = 0
        for batch_index, images in enumerate(loader):
            if batch_index % args.accum == 0:
                optimizer.zero_grad(set_to_none=True)
                window_samples = min(args.accum * args.batch_size, len(data) - batch_index * args.batch_size)
                values = {k: 0.0 for k in names}
            images = images.to(args.device, non_blocking=True)
            losses = forward_losses(model, images, metric)
            if not bool(torch.isfinite(losses["total"])):
                raise FloatingPointError("Non-finite joint loss")
            fraction = images.shape[0] / window_samples
            (losses["total"] * fraction).backward()
            for k in names:
                values[k] += float(losses[k].detach()) * fraction
            seen += images.shape[0]
            epoch_seen += images.shape[0]
            del losses
            if (batch_index + 1) % args.accum and batch_index + 1 < len(loader):
                continue
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1 or step % 20 == 0 or batch_index + 1 == len(loader):
                row = dict(step=step, expected_steps=expected_steps, epoch=epoch, seen=seen,
                           elapsed_seconds=time.time() - started, gradient_norm=float(norm), **values)
                print(json.dumps(row), flush=True)
                with (args.out / "train_log.jsonl").open("a", encoding="utf8") as f:
                    f.write(json.dumps(row) + "\n")
            if step % 1000 == 0 or batch_index + 1 == len(loader) or (args.max_steps and step >= args.max_steps):
                temp = args.out / "checkpoint-last.pth.tmp"
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                step=step, epoch=epoch, seen=seen, protocol=protocol), temp)
                temp.replace(args.out / "checkpoint-last.pth")
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break
        if epoch_seen != len(data):
            raise RuntimeError("Incomplete epoch")
    if not args.max_steps and (step != expected_steps or seen != len(data) * args.epochs):
        raise RuntimeError("Incomplete training coverage")
    state = "probe" if args.max_steps else "joint"
    export_pair(model, args.out, state)
    write_json(args.out / ("PROBE_COMPLETE" if args.max_steps else "TRAINING_COMPLETE"),
               dict(steps=step, seen=seen, status=state))


if __name__ == "__main__":
    main()
