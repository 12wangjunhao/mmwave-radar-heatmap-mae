"""Train the four-view MAE with unpaired measured heatmaps as GAN positives."""

import argparse
from bisect import bisect_right
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.data import DataLoader, Dataset

from models.multimodal_mae import build_heatmap_mae


VIEWS = ("front", "bird", "side", "doppler")
MAX_WIDTH = {"front": 64, "side": 64, "bird": 128, "doppler": 128}
MAE_CONFIGS = {
    "small": dict(embed_dim=128, decoder_embed_dim=128, num_heads=4,
                  num_layers=2, num_decoder_layers=1, mlp_dim=256),
    "archive": dict(embed_dim=1024, decoder_embed_dim=512, num_heads=16,
                    num_layers=8, num_decoder_layers=4, mlp_dim=4096),
}


@lru_cache(maxsize=8)
def read_sequence(directory):
    arrays = {}
    for view in VIEWS:
        path = directory / f"{view}.npy"
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if x.ndim == 4 and x.shape[1] == 1:
            x = x[:, 0]
        if x.ndim != 3 or not x.shape[0]:
            raise ValueError(f"{path}: expected a nonempty [T,H,W] array, got {x.shape}")
        if not (32 <= x.shape[1] <= 128 and 32 <= x.shape[2] <= MAX_WIDTH[view]):
            raise ValueError(f"{path}: size {x.shape[1:]} does not fit the MAE patch grid")
        arrays[view] = x
    if len({x.shape[0] for x in arrays.values()}) != 1:
        raise ValueError(f"{directory}: views have different frame counts")
    return arrays


class HeatmapFrames(Dataset):
    def __init__(self, root):
        self.sequences = sorted({p.parent.resolve() for p in root.rglob("front.npy")})
        if not self.sequences:
            raise ValueError(f"{root}: no directories containing front.npy")
        self.ends = []
        self.sizes = None
        total = 0
        for directory in self.sequences:
            arrays = read_sequence(directory)
            sizes = {view: x.shape[1:] for view, x in arrays.items()}
            if self.sizes is None:
                self.sizes = sizes
            if sizes != self.sizes:
                raise ValueError(f"{directory}: view sizes {sizes} differ from {self.sizes}")
            total += len(arrays["front"])
            self.ends.append(total)

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        sequence = bisect_right(self.ends, index)
        frame = index - (self.ends[sequence - 1] if sequence else 0)
        directory = self.sequences[sequence]
        batch = {}
        for view, array in read_sequence(directory).items():
            x = np.array(array[frame], dtype=np.float32, copy=True)
            if not np.isfinite(x).all() or x.min() < -1e-6 or x.max() > 1 + 1e-6:
                raise ValueError(f"{directory}/{view}.npy frame {frame}: expected values in [0,1]")
            batch[view] = torch.from_numpy(x).clamp_(0, 1)
        return batch


class PatchDiscriminator(nn.Sequential):
    def __init__(self, width=32):
        layers = []
        channels = 1
        for features in (width, width * 2, width * 4):
            layers.append(spectral_norm(nn.Conv2d(channels, features, 4, stride=2, padding=1)))
            if channels != 1:
                layers.append(nn.InstanceNorm2d(features))
            layers.append(nn.LeakyReLU(0.2))
            channels = features
        layers.append(spectral_norm(nn.Conv2d(channels, 1, 4, padding=1)))
        super().__init__(*layers)


def patch_scores(discriminators, views):
    return {
        view: discriminators[view](x.unsqueeze(1).clamp(0, 1).mul(2).sub(1))
        for view, x in views.items()
    }


def discriminator_step(discriminators, optimizer, fake, real, r1_weight):
    discriminators.train().requires_grad_(True)
    optimizer.zero_grad(set_to_none=True)
    real = {view: x.detach().requires_grad_(r1_weight > 0) for view, x in real.items()}
    real_scores = patch_scores(discriminators, real)
    fake_scores = patch_scores(discriminators, {view: x.detach() for view, x in fake.items()})
    loss = torch.stack([
        ((real_scores[view] - 1).square().mean() + fake_scores[view].square().mean()) / 2
        for view in VIEWS
    ]).mean()

    if r1_weight > 0:
        score = sum(x.flatten(1).mean(1).sum() for x in real_scores.values())
        gradients = torch.autograd.grad(score, tuple(real.values()), create_graph=True)
        penalty = torch.stack([g.flatten(1).square().sum(1).mean() for g in gradients]).mean()
        loss = loss + r1_weight * penalty / 2

    loss.backward()
    optimizer.step()
    return loss.detach()


def gaussian_blur(x, sigma):
    radius = int(2 * sigma + 0.5)
    coordinates = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (coordinates / sigma).square())
    kernel = kernel / kernel.sum()
    x = x.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), kernel.view(1, 1, -1, 1))
    return x.squeeze(1)


def dog(x):
    return gaussian_blur(x, 1.0) - gaussian_blur(x, 2.0)


def augment(batch, method):
    if method == "blur":
        return {view: gaussian_blur(x, 1.0) for view, x in batch.items()}
    # Shift only strong returns. Zero padding prevents wraparound at the edge.
    return {
        view: (x + 0.35 * F.pad((x * (x >= 0.4))[..., :-3], (3, 0))).clamp(0, 1)
        for view, x in batch.items()
    }


def cycle(loader):
    while True:
        yield from loader


def to_device(batch, device):
    return {view: x.to(device) for view, x in batch.items()}


@torch.no_grad()
def evaluate(generator, loader, device, seed):
    totals = dict(mse=0.0, ssim=0.0, peak_px=0.0, peak_value=0.0)
    count = 0
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(cuda_devices[0]):
                torch.cuda.manual_seed(seed)
        for batch in loader:
            target = to_device(batch, device)
            predicted, _ = generator.predict_heatmaps(target)
            for view in VIEWS:
                prediction = predicted[view].clamp(0, 1)
                reference = target[view]
                width = reference.shape[-1]
                pred_peak, pred_index = prediction.flatten(1).max(1)
                true_peak, true_index = reference.flatten(1).max(1)
                dy = pred_index // width - true_index // width
                dx = pred_index % width - true_index % width
                totals["mse"] += (prediction - reference).square().flatten(1).mean(1).sum().item()
                totals["peak_px"] += torch.hypot(dx.float(), dy.float()).sum().item()
                totals["peak_value"] += (pred_peak - true_peak).abs().sum().item()
                totals["ssim"] += sum(
                    structural_similarity(a, b, data_range=1.0)
                    for a, b in zip(prediction.cpu().numpy(), reference.cpu().numpy())
                )
                count += len(reference)
    return {name: float(value / count) for name, value in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-train", type=Path, required=True)
    parser.add_argument("--real-train", type=Path, help="Measured sequences used by PatchGAN")
    parser.add_argument("--real-val", type=Path, required=True, help="Held-out measured sequences")
    parser.add_argument("--output", type=Path, default=Path("outputs/mae_gan.pth"))
    parser.add_argument("--init-mae", type=Path, help="Initialize the generator from MAE weights")
    parser.add_argument("--model", choices=MAE_CONFIGS, default="small")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--disc-lr", type=float, default=1e-4)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--augment", choices=("none", "blur", "ghost"), default="none")
    parser.add_argument("--adv-start", type=int, default=20000, help="Reconstruction-only steps")
    parser.add_argument("--adv-ramp", type=int, default=10000)
    parser.add_argument("--adv-weight", type=float, default=3.0)
    parser.add_argument("--dog-weight", type=float, default=1.0)
    parser.add_argument("--r1-gamma", type=float, default=1.0)
    parser.add_argument("--r1-every", type=int, default=16)
    parser.add_argument("--ema", type=float, default=0.999)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.adv_ramp, args.r1_every) < 1:
        parser.error("step counts and batch size must be positive")
    if not 1 / 64 <= args.mask_ratio <= 63 / 64:
        parser.error("mask ratio must leave at least one visible and one hidden patch per view")
    if not 0 <= args.ema < 1 or min(args.lr, args.disc_lr) <= 0:
        parser.error("EMA must be in [0,1) and learning rates must be positive")
    if min(args.adv_weight, args.dog_weight, args.r1_gamma, args.adv_start) < 0:
        parser.error("loss weights and adversarial start must be nonnegative")
    if args.adv_weight and (args.real_train is None or args.adv_start >= args.steps):
        parser.error("GAN training needs --real-train and --adv-start smaller than --steps")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    sim = HeatmapFrames(args.sim_train)
    val = HeatmapFrames(args.real_val)
    real = HeatmapFrames(args.real_train) if args.adv_weight else None
    if sim.sizes != val.sizes or (real is not None and real.sizes != sim.sizes):
        raise ValueError("Each view must have the same dimensions across data splits")
    if set(sim.sequences) & set(val.sequences):
        raise ValueError("Simulated training and measured validation share sequence directories")
    if real is not None and set(real.sequences) & (set(sim.sequences) | set(val.sequences)):
        raise ValueError("PatchGAN positives must come from a separate measured training split")

    source_rng = torch.Generator().manual_seed(args.seed)
    sim_batches = cycle(DataLoader(sim, batch_size=args.batch_size, shuffle=True, generator=source_rng))
    val_loader = DataLoader(val, batch_size=args.batch_size)
    if real is not None:
        real_rng = torch.Generator().manual_seed(args.seed + 1)
        real_batches = cycle(DataLoader(real, batch_size=args.batch_size, shuffle=True, generator=real_rng))
        discriminators = nn.ModuleDict({view: PatchDiscriminator() for view in VIEWS}).to(device)
        disc_optimizer = torch.optim.AdamW(discriminators.parameters(), lr=args.disc_lr, betas=(0.5, 0.999))

    config = dict(MAE_CONFIGS[args.model], mask_ratio=args.mask_ratio)
    # Keep initialization identical when comparing this run to --adv-weight 0.
    torch.manual_seed(args.seed)
    generator = build_heatmap_mae(config).to(device)
    if args.init_mae:
        checkpoint = torch.load(args.init_mae, map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state_dict", checkpoint)
        generator.load_state_dict({key.removeprefix("module."): x for key, x in state.items()})
    ema = deepcopy(generator).eval().requires_grad_(False)
    gen_optimizer = torch.optim.AdamW(generator.parameters(), lr=args.lr, weight_decay=0.05)
    aug_rng = torch.Generator().manual_seed(args.seed + 2)

    for step in range(1, args.steps + 1):
        clean = to_device(next(sim_batches), device)
        aug_prob = min(step / (0.6 * args.steps), 1.0)
        inputs = clean
        if args.augment != "none" and torch.rand((), generator=aug_rng).item() < aug_prob:
            inputs = augment(clean, args.augment)

        prediction, masks = generator.predict_heatmaps(inputs)
        masked_losses = []
        for view in VIEWS:
            squared = (prediction[view] - clean[view]).square()
            mask = masks[view]
            masked_losses.append(squared.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1))
        recon = torch.stack(masked_losses).mean()
        gen_loss = 10 * recon
        adv_step = step - args.adv_start
        if args.dog_weight and (real is None or adv_step > 0):
            perceptual = torch.stack([
                F.l1_loss(dog(prediction[view]), dog(clean[view])) for view in VIEWS
            ]).mean()
            gen_loss = gen_loss + args.dog_weight * perceptual

        disc_loss = None
        if real is not None and adv_step > 0:
            measured = to_device(next(real_batches), device)
            r1_weight = args.r1_gamma * args.r1_every if adv_step % args.r1_every == 0 else 0.0
            disc_loss = discriminator_step(discriminators, disc_optimizer, prediction, measured, r1_weight)

            discriminators.eval().requires_grad_(False)
            scores = patch_scores(discriminators, prediction)
            adversarial = torch.stack([(x - 1).square().mean() for x in scores.values()]).mean()
            adv_weight = args.adv_weight * min(adv_step / args.adv_ramp, 1.0)
            gen_loss = gen_loss + adv_weight * adversarial

        gen_optimizer.zero_grad(set_to_none=True)
        gen_loss.backward()
        gen_optimizer.step()
        with torch.no_grad():
            for average, current in zip(ema.parameters(), generator.parameters()):
                average.lerp_(current, 1 - args.ema)

        if step in (1, args.steps) or step % 100 == 0 or (real is not None and adv_step == 1):
            line = f"{step:>7}  masked_mse={recon.item():.6f}  g={gen_loss.item():.5f}"
            if disc_loss is not None:
                line += f"  d={disc_loss.item():.5f}"
            print(line, flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(ema, val_loader, device, seed=args.seed)
            print(f"val {step:>7}  " + "  ".join(f"{k}={v:.6f}" for k, v in metrics.items()), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / args.output.name
        torch.save({
            "model_state_dict": ema.state_dict(),
            "model_config": config,
            "iteration": args.steps,
            "metrics": metrics,
        }, temporary)
        temporary.replace(args.output)
    print(f"Saved EMA generator to {args.output}")


if __name__ == "__main__":
    main()
