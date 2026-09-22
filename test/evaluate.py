"""Export fixed-protocol Kodak256 reconstructions and token-level records."""
import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Resize, ToTensor, ToPILImage
from model import load_pair
from model.load import sha256
from model.recovery import recover_classic, recover_apir


def configure():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def channel(truth, percent, image_index, mask_id):
    generator = torch.Generator(device="cpu").manual_seed(1234 + image_index)
    mask = torch.zeros(256, dtype=torch.bool)
    mask[torch.randperm(256, generator=generator)[:round(percent / 100 * 256)]] = True
    mask = mask.reshape(1, -1).to(truth.device)
    erased = truth.clone()
    erased[mask] = mask_id
    return erased, mask


def recover(predictor, erased, mask, policy, image_index, percent, rounds=5):
    seed = 4321 + 1000 * image_index + percent
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    count = int(mask.sum())
    if not count:
        return erased.clone()
    if policy == "classic":
        return recover_classic(predictor, erased.clone(), count, rounds, 4.5)
    if policy == "apir":
        return recover_apir(predictor, erased.clone(), count, rounds, eta=0.5, temperature=1.0)
    raise ValueError("Unsupported recovery policy")


def save_image(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    ToPILImage()(image.squeeze(0).detach().cpu().clamp(0, 1)).save(path)


def load_image(path, device):
    with Image.open(path) as image:
        return ToTensor()(Resize((256, 256))(image.convert("RGB"))).unsqueeze(0).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--etr", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rates", type=int, nargs="+", default=[0, 20, 40, 60])
    parser.add_argument("--policies", nargs="+", choices=["classic", "apir"], default=["classic", "apir"])
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates all images; 1 runs a smoke test")
    parser.add_argument("--gpu-memory-fraction", type=float, default=1.0)
    args = parser.parse_args()
    if len(set(args.rates)) != len(args.rates) or any(r < 0 or r > 100 for r in args.rates):
        parser.error("rates must be unique percentages in [0,100]")
    if len(set(args.policies)) != len(args.policies) or args.limit < 0:
        parser.error("policies must be unique and limit nonnegative")
    if not 0 < args.gpu_memory_fraction <= 1:
        parser.error("gpu-memory-fraction must be in (0,1]")
    paths = sorted(p for p in args.data.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".ppm", ".bmp"))
    if args.limit:
        paths = paths[:args.limit]
    if not paths or len({p.stem for p in paths}) != len(paths):
        parser.error("Expected nonempty image directory with unique filename stems")
    configure()
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, torch.device(args.device))
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer, predictor, manifest = load_pair(args.tokenizer, args.etr, args.manifest, args.device)
    protocol = dict(model="ROBUST-TokCom", grid=16, codebook_size=1024, image_size=256,
                    bpp=0.0390625, bpp_scope="fixed-length token payload, excluding headers and channel coding",
                    rates=args.rates, policies=args.policies, rounds=5, eta=0.5, temperature=1.0,
                    choice_temperature=4.5, mask="exact-count CPU randperm; seed=1234+sorted image index",
                    recovery_seed="4321+1000*image_index+percent", pair=manifest,
                    inputs=[dict(name=p.name, sha256=sha256(p)) for p in paths],
                    torch=torch.__version__, device=args.device)
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    fields = ["image", "policy", "pe", "bpp", "reference", "reconstruction", "mask_sha256", "token_accuracy"]
    records = 0
    with torch.no_grad(), (args.out / "records.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, path in enumerate(paths):
            image = load_image(path, args.device)
            reference = Path("reference") / (path.stem + ".png")
            save_image(image, args.out / reference)
            truth = tokenizer.encode_indices(image)
            for rate in args.rates:
                erased, mask = channel(truth, rate, index, predictor.mask_token_label)
                mask_hash = hashlib.sha256(mask.cpu().numpy().tobytes()).hexdigest()
                for policy in args.policies:
                    result = recover(predictor, erased, mask, policy, index, rate)
                    if not torch.equal(result[~mask], truth[~mask]):
                        raise RuntimeError("A successfully received token was modified")
                    reconstruction = Path(policy) / f"pe{rate:03d}" / (path.stem + ".png")
                    save_image(tokenizer.decode_indices(result), args.out / reconstruction)
                    token_dir = args.out / "tokens" / policy / f"pe{rate:03d}"
                    token_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(token_dir / (path.stem + ".npz"),
                                        source=truth.cpu().numpy(), recovered=result.cpu().numpy(), mask=mask.cpu().numpy())
                    writer.writerow(dict(image=path.name, policy=policy, pe=rate, bpp=0.0390625,
                                         reference=reference.as_posix(), reconstruction=reconstruction.as_posix(),
                                         mask_sha256=mask_hash, token_accuracy=float(result[mask].eq(truth[mask]).float().mean()) if mask.any() else 1.0))
                    stream.flush()
                    records += 1
            print(json.dumps(dict(images=index + 1, total=len(paths), records=records)), flush=True)
    (args.out / "COMPLETE").write_text(json.dumps(dict(images=len(paths), records=records)) + "\n")


if __name__ == "__main__":
    main()
