"""Export fixed-protocol Kodak256 reconstructions and token-level records."""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Resize, ToTensor, ToPILImage
from model import load_pair
from model.load import RELEASES, sha256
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
    protocol = dict(model="TEC", grid=16, codebook_size=1024, image_size=256,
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


def watermark_run():
    """Encode the fixed ImageNet cohort or score real Watermark observations."""
    from scipy.io import loadmat, savemat
    from torchvision.models import resnet50

    parser = argparse.ArgumentParser(prog="python -m test.evaluate watermark", description=watermark_run.__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("encode", "score"):
        options = modes.add_parser(mode)
        options.add_argument("--weights", type=Path, required=True, help="Directory containing the joint pair")
        options.add_argument("--out", type=Path, required=True)
        options.add_argument("--device", default="cuda:0")
    modes.choices["encode"].add_argument("--data", type=Path, required=True)
    modes.choices["encode"].add_argument("--ids", type=int, nargs="+", help="Optional zero-based image IDs for a smoke test")
    modes.choices["score"].add_argument("--received", type=Path, required=True, help="rx.mat from replay_dgdr")
    modes.choices["score"].add_argument("--classifier", type=Path, required=True, help="ResNet-50 weights 0676ba61")
    args = parser.parse_args(sys.argv[2:])
    if args.out.exists():
        parser.error("Choose a new output path.")

    configure()
    device = torch.device(args.device)
    weight = args.weights
    codec, predictor, manifest = load_pair(weight / "tokenizer.pth", weight / "etr.pth", weight / "pair.json", device)
    joint = RELEASES["joint16_20260927"]
    if manifest.get("release_id") != "joint16_20260927" and not (
        manifest.get("release_id") is None and
        all(manifest.get(name + "_sha256") == digest for name, digest in joint.items())
    ):
        parser.error("The Watermark experiment uses the original joint 16x16 checkpoint pair.")

    def measure(function):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        value = function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return value, time.perf_counter() - start

    with torch.inference_mode():
        if args.mode == "encode":
            if args.out.suffix != ".mat":
                parser.error("Transmit output should be a .mat file.")
            paths = watermark_image_paths(args.data)
            ids = list(range(len(paths))) if args.ids is None else sorted(args.ids)
            if len(ids) != len(set(ids)) or any(not 0 <= i < len(paths) for i in ids):
                parser.error("Image IDs must be unique integers from 0 to 999.")
            tokens = np.empty((len(ids), 256), dtype=np.uint16)
            encode_s = np.empty(len(ids), dtype=np.float64)
            codec.encode_indices(load_image(paths[ids[0]], device))
            for row, image_id in enumerate(ids):
                x = load_image(paths[image_id], device)
                def encode():
                    return codec.encode_indices(x).cpu().numpy().reshape(-1)

                measurements = [measure(encode) for _ in range(3)]
                tokens[row] = measurements[-1][0]
                encode_s[row] = np.median([elapsed for _, elapsed in measurements])
            image = np.asarray(ids, dtype=np.int32)
            savemat(args.out, dict(image=image, label=image // 50, tokens=tokens, encode_s=encode_s))
            print(f"Encoded {len(ids)} images.")
        else:
            if sha256(args.classifier) != "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a":
                parser.error("Use the pinned ResNet-50 weights resnet50-0676ba61.pth.")
            classifier = resnet50().eval()
            classifier.load_state_dict(torch.load(args.classifier, map_location="cpu"))
            classifier.to(device)
            score_watermark(loadmat(args.received), args.out, codec, predictor, classifier, device, measure)


def watermark_image_paths(root):
    """Use all 50 validation images from each of the first 20 ImageNet classes."""
    classes = (
        "n01440764", "n01443537", "n01484850", "n01491361", "n01494475",
        "n01496331", "n01498041", "n01514668", "n01514859", "n01518878",
        "n01530575", "n01531178", "n01532829", "n01534433", "n01537544",
        "n01558993", "n01560419", "n01580077", "n01582220", "n01592084",
    )
    paths = []
    for name in classes:
        files = sorted(p for p in (root / name).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if len(files) != 50:
            raise ValueError(f"Expected 50 ImageNet validation images in {root/name}, found {len(files)}")
        paths.extend(files)
    return paths


def score_watermark(observations, out, codec, predictor, classifier, device, measure):
    ids = observations["rx_tokens"]
    visible = observations["visible"].astype(bool)
    columns = ("image_id", "label", "snr_dB", "locked", "air_s", "encode_s", "modem_s")
    image, labels, dbs, locked, air, encode, modem = [observations[key].reshape(-1) for key in columns]
    if ids.shape != (len(image), 256) or visible.shape != ids.shape or (ids >= 1024).any():
        raise ValueError("Invalid 16x16 received token grid.")
    if not np.array_equal(labels, image // 50) or visible[~locked.astype(bool)].any():
        raise ValueError("Received records disagree with the fixed cohort or lock status.")
    mean = torch.tensor([.485, .456, .406], device=device)[:, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[:, None, None]

    def repair(grid, keep):
        keep_tensor = torch.as_tensor(keep, device=device)[None]
        received = torch.tensor(grid.astype(np.int64), device=device)[None]
        masked = received.masked_fill(~keep_tensor, predictor.mask_token_label)
        return recover_apir(predictor, masked, int((~keep).sum()), num_iter=3, eta=.5, temperature=1.)

    def decode(recovered):
        rgb = codec.decode_indices(recovered).clamp(0, 1)
        return (rgb[0].permute(1, 2, 0) * 255).byte().cpu().numpy()

    def classify(pixels, label):
        crop = torch.tensor(pixels.copy(), device=device).permute(2, 0, 1).float()[:, 16:240, 16:240] / 255
        return int(int(label) in classifier(((crop - mean) / std)[None]).topk(5).indices[0].tolist())

    # Warm codec, recovery and classifier before collecting per-image times.
    warmup = np.flatnonzero(locked.astype(bool) & (~visible).any(axis=1))
    if warmup.size:
        row = warmup[0]
        classify(decode(repair(ids[row], visible[row])), labels[row])

    bit_weights = np.arange(9, -1, -1)
    header = ("image", "label", "snr_dB", "output", "top5", "air_s", "encode_s", "modem_s",
              "apir_s", "decode_s", "observation_sha256")
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row, grid in enumerate(ids):
            keep = visible[row]
            apir_s = decode_s = hit = 0
            if locked[row]:
                recovered, apir_s = measure(lambda: repair(grid, keep))
                pixels, decode_s = measure(lambda: decode(recovered))
                hit = classify(pixels, labels[row])
            wire = np.packbits(((grid[:, None] >> bit_weights) & 1).ravel())
            digest = hashlib.sha256(wire.tobytes() + np.packbits(keep).tobytes()).hexdigest()
            writer.writerow((image[row], labels[row], dbs[row], int(locked[row]), hit, air[row], encode[row],
                             modem[row], apir_s, decode_s, digest))
    print(f"Scored {len(ids)} received observations.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["watermark"]:
        watermark_run()
    else:
        main()
