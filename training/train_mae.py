"""Single-Frame Multi-Modal MAE Pretraining Script (time-space factorized)

Usage:
  python train_mae.py --name sf_mae
  python train_mae.py --name sf_mae

This script trains a single-frame (2D) multi-modal MAE.
"""

import os
import json
import argparse
import logging
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.adamw import AdamW
from torch.utils.tensorboard.writer import SummaryWriter

# Data & utils
from mmMoToken.datasets import get_seq_data_loaders
from mmMoToken.configs import get_config, model_config
from mmMoToken.utils.visualization import visualize_reconstructions

# Model (single-frame 2D MAE)
from mmMoToken.models.heatmap_mae.multimodal_mae import build_heatmap_mae
import random

import torch.nn.functional as F
import math

def augment_heatmap(x):
    """这里写你自己的增强，例如噪声/模糊/色彩偏移/直方图匹配等"""
    noise = torch.randn_like(x) * 0.1
    return x + noise

def augment_gaussianblur(x, ksize=5, sigma=1.0):
    """
    对热图批次 (B, L, H, W) 进行高斯模糊增强
    输入 x 是 torch.Tensor（你的 dataloader 输出）
    输出为同维度 Tensor
    """
    B, L, H, W = x.shape #L=1
    device = x.device

    # 生成卷积核
    ax = torch.arange(ksize, device=device) - ksize // 2
    xx, yy = torch.meshgrid(ax, ax, indexing='xy')
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, ksize, ksize)

    # 输入 reshape -> (B*L, 1, H, W)
    x_reshaped = x.reshape(B * L, 1, H, W)

    # 进行卷积模糊
    blurred = F.conv2d(x_reshaped, kernel, padding=ksize // 2)

    # reshape 回到 (B, L, H, W)
    blurred = blurred.reshape(B, L, H, W)

    return blurred
def augment_gasussiannoise(x: torch.Tensor, sigma=0.03, percentage=False):

    # 统一形状为 (B, L, H, W)
    orig_shape = x.shape
    B, C, H, W = x.shape
    device = x.device

    # 生成噪声
    if percentage:
        # 每个样本一个随机 sigma
        sigmas = torch.rand(B, 1, 1, 1, device=device) * sigma
    else:
        # 所有样本相同 sigma
        sigmas = torch.full((B, 1, 1, 1), sigma, device=device)

    noise = torch.randn_like(x) * sigmas
    out = x + noise

    # clip 防止越界
    out = torch.clamp(out, 0.0, 1.0)

    # reshape 回原形状
    if len(orig_shape) == 3:
        out = out.squeeze(1)
    elif len(orig_shape) == 5:
        out = out.reshape(orig_shape)

    return out

def augment_ghost(x: torch.Tensor, shift=3, base_decay=0.7, threshold=0.4):
    """
    Torch 版本的批量 ghost-shift 重影增强。
    函数等价于 numpy 版本 ghost_shift_batch_energy_additive。

    输入：
        x: torch.Tensor，形状 (B,H,W) 或 (B,1,H,W) 或 (B,L,H,W)，范围 [0,1] 或 [-1,1]

    输出：
        同形状 torch.Tensor，范围 [0,1]
    """

    B, L, H, W = x.shape

    # ---- normalize to [0,1] ----
    x = torch.clamp(x, 0.0, 1.0)

    out = x.clone()

    for i in range(B):

        energy = x[i, 0]  # shape (H,W)
        output_energy = out[i, 0]  # shape (H,W)

        # Step 1: mask
        mask = energy > threshold  # boolean mask

        ys, xs = torch.where(mask)

        if len(xs) > 0:
            # shift only along x-axis
            target_xs = xs + shift
            target_ys = ys

            # boundary filter
            valid = target_xs < W
            xs = xs[valid]
            ys = ys[valid]
            target_xs = target_xs[valid]
            target_ys = target_ys[valid]

            if len(xs) > 0:
                ghost_energy = energy[ys, xs] * (base_decay ** shift)

                # scatter-add（等价于 numpy 的 np.add.at）
                output_energy[target_ys, target_xs] += ghost_energy

        out[i, 0] = torch.clamp(output_energy, 0.0, 1.0)

        return out

def augment_peakgaussian(data, threshold=0.15, sigma=1, scale=0.05):
    """
    GPU版：
    - 每个大于阈值的点生成高斯光晕
    - 光晕重叠区域取最大值
    - 最后叠加到原图上
    """
    device = data.device
    mask = (data > threshold).float()  # (N,1,H,W)

    ksize = int(6*sigma + 1)
    pad = ksize // 2

    # 创建高斯核
    ax = torch.linspace(-(ksize//2), ksize//2, ksize, device=device)
    xx, yy = torch.meshgrid(ax, ax, indexing='xy')
    kernel = torch.exp(-(xx**2 + yy**2)/(2*sigma**2))
    kernel /= kernel.max()
    kernel = kernel.view(1,1,ksize,ksize)

    # 使用卷积生成每个点的高斯光晕
    halo = F.conv2d(mask, kernel, padding=pad)

    # 将光晕场取最大值（近似 CPU np.maximum）
    halo_max = F.max_pool2d(halo, kernel_size=ksize, stride=1, padding=pad)

    # 缩放并加到原图
    halo_scaled = scale * torch.clamp(halo_max, 0., 1.)
    result = torch.clamp(data + halo_scaled, 0., 1.)

    return result


def random_percentage_change_torch(x: torch.Tensor,
                                   low: float = 0.9,
                                   high: float = 1.1,
                                   threshold: float = 0.3,
                                   mode: int = 1):
    """
    Torch版本的随机比例变换，与 numpy 实现等价
    输入:
        x: torch.Tensor, 形状可为 (B,H,W), (B,1,H,W) 或 (B,L,H,W)
           取值范围应为 [0,1]

    参数:
        low/high: 随机比例区间
        threshold: 仅 mode=3 使用
        mode:
            1 - 每个像素单独随机化
            2 - 整张图使用相同比例
            3 - 仅对高于 threshold 的像素进行随机比例增强

    输出:
        与输入形状一致的增强结果
    """

    orig_shape = x.shape
    device = x.device

    # ---- 统一到 (B*L, 1, H, W) 方便处理 ----
    if x.dim() == 3:
        x = x.unsqueeze(1)
    elif x.dim() == 4:
        pass
    elif x.dim() == 5:
        B, L, H, W = x.shape
        x = x.reshape(B * L, 1, H, W)
    else:
        raise ValueError(f"Unsupported input shape: {orig_shape}")

    B, C, H, W = x.shape

    if mode == 1:
        # ---- 每个像素单独采样 ----
        factors = torch.empty((B, 1, H, W), device=device).uniform_(low, high)
        out = x * factors

    elif mode == 2:
        # ---- 整张图使用同一比例 ----
        factors = torch.empty((B, 1, 1, 1), device=device).uniform_(low, high)
        out = x * factors

    elif mode == 3:
        # ---- 仅对大于 threshold 的位置单独采样 ----
        out = x.clone()
        mask = (x > threshold)

        # 为 mask 各位置采样一个独立随机因子
        random_vals = torch.empty_like(out).uniform_(low, high)

        # 应用
        out = out * torch.where(mask, random_vals, torch.ones_like(out))

    else:
        raise ValueError("mode must be 1, 2, or 3")

    # 保证范围 [0,1]
    out = torch.clamp(out, 0., 1.)

    # ---- reshape 回原始维度 ----
    if len(orig_shape) == 3:
        return out.squeeze(1)
    elif len(orig_shape) == 5:
        return out.reshape(orig_shape)

    return out

def augment_sharpen(x, ksize=5, sigma=1.0, alpha=1.5):
    """
    对热图批次 (B, L, H, W) 进行锐化增强 (Unsharp Masking)

    参数:
        x: 输入热图 tensor
        ksize: 模糊核大小 (必须为奇数)
        sigma: 模糊核的标准差
        alpha: 锐化强度系数 (alpha > 0)。
               alpha 越大，峰值越尖，边缘对比度越强。
               通常取 0.5 ~ 2.0 之间。
    """
    B, L, H, W = x.shape
    device = x.device

    # --- 第一步：制造一个模糊版本 (直接复用高斯模糊逻辑) ---
    # 生成高斯核
    ax = torch.arange(ksize, device=device) - ksize // 2
    xx, yy = torch.meshgrid(ax, ax, indexing='xy')
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()  # 归一化，保证能量守恒
    kernel = kernel.view(1, 1, ksize, ksize)

    # 变形并卷积
    x_reshaped = x.reshape(B * L, 1, H, W)
    blurred = F.conv2d(x_reshaped, kernel, padding=ksize // 2)
    blurred = blurred.reshape(B, L, H, W)

    # --- 第二步：执行锐化公式 ---
    # 公式：Sharpened = Original + alpha * (Original - Blurred)
    # 理解：(Original - Blurred) 提取出了图像的高频细节（边缘、尖峰）
    detail = x - blurred
    sharpened = x + alpha * detail

    # --- 第三步：关键的后处理 (Clamp) ---
    # 锐化会产生“振铃效应”，即峰值周围会出现负数值的“凹坑”。
    # 热图通常代表概率或置信度，不能为负数，必须截断。
    sharpened = torch.clamp(sharpened, min=0.0, max=1.0)

    return sharpened


def update_lr_warm_up(optimizer, nb_iter, warm_up_iter, lr):
    """Gradually increase learning rate during warm-up phase"""
    current_lr = lr * (nb_iter + 1) / (warm_up_iter + 1)
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr
    return optimizer, current_lr


def cycle(dataloader):
    """Create an infinite iterator over a dataloader"""
    while True:
        for data in dataloader:
            yield data


@torch.no_grad()
def evaluate(model, dataloader, iteration, device, logger, writer, cfg):
    """Evaluate the model on the validation set"""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    logger.info(f"Starting evaluation for iteration {iteration}...")

    for batch in tqdm(dataloader, dynamic_ncols=True, desc=f"Evaluating iteration {iteration}"):
        # Gather modalities
        modality_data = {}
        for modality in cfg.DATASETS.MODALITIES:
            if modality in batch:
                modality_data[modality] = batch[modality].to(device).float()

        # Forward
        loss, _, _ = model(modality_data, mask_ratio=cfg.TRAIN.VAL_MASK_RATIO)
        if isinstance(loss, torch.Tensor) and loss.dim() > 0:
            loss = loss.mean()

        total_loss += float(loss.item())
        total_batches += 1

        # Only visualize first batch (optional)
        if total_batches == 1 and getattr(cfg.TRAIN, "LOG_RECONSTRUCTION_IMAGES", False):
            try:
                model_to_eval = model
                recon = model_to_eval.reconstruct_full(
                    {m: modality_data[m] for m in cfg.DATASETS.MODALITIES if m in modality_data}, mask_ratio=cfg.TRAIN.VAL_MASK_RATIO
                )
                visualize_reconstructions(
                    writer,
                    iteration,
                    recon,
                    {m: modality_data[m] for m in cfg.DATASETS.MODALITIES if m in modality_data},
                    masks=None,
                    max_images=6,
                )
            except Exception as e:
                logger.warning(f"Reconstruction visualization failed: {e}")

    avg_loss = total_loss / max(1, total_batches)
    logger.info(f"Validation loss: {avg_loss:.6f}")
    writer.add_scalar("val/loss", avg_loss, iteration)
    return avg_loss


def main():
    torch.manual_seed(123)
    parser = argparse.ArgumentParser(description="Train a single-frame multi-modal MAE (2D)")
    parser.add_argument("--name", type=str, required=True, help="Experiment name")
    parser.add_argument("--config", type=str, default="mmMoToken/configs/heatmap_mae.yaml", help="Path to config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")

    args = parser.parse_args()

    # Device
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"🖥️  using device: {device}")

    # Config
    cfg = get_config(args.config)

    # Output dir
    out_dir = os.path.join("checkpoints", args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg.dump(), f, indent=4)

    # Logger
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("mae_training")
    fh = logging.FileHandler(os.path.join(out_dir, "training.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    writer = SummaryWriter(out_dir)
    logger.info(f"Configuration:\n{cfg}")

    # Train params
    lr = cfg.TRAIN.LR
    total_steps = cfg.TRAIN.TOTAL_STEPS
    log_freq = cfg.TRAIN.LOG_FREQ
    eval_freq = cfg.TRAIN.EVAL_FREQ
    weight_decay = cfg.TRAIN.WEIGHT_DECAY
    mask_ratio = cfg.TRAIN.MASK_RATIO

    # Data
    logger.info("Loading data...")
    train_loader, val_loader = get_seq_data_loaders(model_cfg=cfg, device=device, experiment_name=args.name)

    # 添加数据加载器检查
    print("🔍 检查数据加载器...")
    print(f"📊 训练数据加载器长度: {len(train_loader)}")
    print(f"🔍 验证数据加载器长度: {len(val_loader)}")

    # 测试数据加载
    try:
        test_batch = next(iter(train_loader))
        print("✅ 数据加载测试成功")
        print(f"📦 Batch类型: {type(test_batch)}")
        if isinstance(test_batch, dict):
            print(f"🎯 Batch键: {list(test_batch.keys())}")
            for k, v in test_batch.items():
                if torch.is_tensor(v):
                    print(f"   {k}: {v.shape} | 设备: {v.device}")
        print("💾 GPU内存使用:",
              f"{torch.cuda.memory_allocated() / 1024 ** 3:.2f}GB" if torch.cuda.is_available() else "N/A")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    train_it = cycle(train_loader)

    # Model
    logger.info("Building SINGLE-FRAME (2D) MultiMAE...")
    model = build_heatmap_mae({
        "embed_dim": cfg.MODEL.HEATMAP_MAE.EMBED_DIM,
        "decoder_embed_dim": cfg.MODEL.HEATMAP_MAE.DECODER_EMBED_DIM,
        "num_heads": cfg.MODEL.HEATMAP_MAE.NUM_HEADS,
        "num_layers": cfg.MODEL.HEATMAP_MAE.NUM_LAYERS,
        "num_decoder_layers": getattr(cfg.MODEL.HEATMAP_MAE, "NUM_DECODER_LAYERS", 1),
        "mlp_dim": cfg.MODEL.HEATMAP_MAE.MLP_DIM,
        "dropout": getattr(cfg.MODEL.HEATMAP_MAE, "DROP_RATE", 0.0),
        "mask_ratio": mask_ratio,
        "val_mask_ratio": cfg.TRAIN.VAL_MASK_RATIO,
        "modalities": cfg.DATASETS.MODALITIES,

        'img_sizes': {'front': (128, 64), 'side': (128, 64), 'bird': (128, 128), 'doppler': (128, 128)},
        'patch_sizes': {'front': (16, 8), 'side': (16, 8), 'bird': (16, 16), 'doppler': (16, 16)},
    }, cfg=cfg).to(device)

    # 检查模型设备
    print(f"🎯 模型设备: {next(model.parameters()).device}")
    print(f"💾 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = torch.nn.DataParallel(model)

    # Optim & scheduler
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    #lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[total_steps + 1], gamma=1.0)
    warm_up_iter = getattr(cfg.TRAIN, "WARM_UP_STEPS", 1500)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warm_up_iter,
        eta_min=5.0e-5  # 可以设得更小
    )
    #logger.info(f"Using constant LR: {lr}")
    logger.info("Using CosineAnnealingLR")

    # Resume
    start_iter = 0
    if args.resume and os.path.isfile(args.resume):
        logger.info(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        lr_scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_iter = ckpt.get("iteration", 0)
        logger.info(f"Resumed at iteration {start_iter}")

        # 👇 手动恢复学习率为配置文件中的值
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        logger.info(f"Manually reset LR to {lr:.6e}")

    # Train
    model.train()
    logger.info("Starting training...")
    best_val = float("inf")
    current_lr = lr

    # 添加训练进度显示
    print("=" * 60)
    print("🚀 开始训练循环!")
    print(f"📈 总步数: {total_steps}")
    print(f"📝 日志频率: 每 {log_freq} 步")
    print(f"🔍 验证频率: 每 {eval_freq} 步")
    print("=" * 60)

    # 添加时间跟踪
    import time
    start_time = time.time()
    last_log_time = start_time

    for it in range(start_iter, total_steps):
        # 显示进度
        if it % 10 == 0:  # 每10步显示一次进度
            progress = (it - start_iter) / (total_steps - start_iter) * 100
            elapsed = time.time() - start_time
            if it > start_iter:
                eta = elapsed * (total_steps - it) / (it - start_iter)
            else:
                eta = 0
            print(f"⏳ 进度: {it}/{total_steps} ({progress:.1f}%) | 用时: {elapsed:.0f}s | ETA: {eta:.0f}s", end='\r')

        try:
            # 获取batch数据
            batch_start = time.time()
            batch = next(train_it)
            data_time = time.time() - batch_start

            # 准备模态数据
            modality_data = {}
            for m in cfg.DATASETS.MODALITIES:
                if m in batch:
                    modality_data[m] = batch[m].to(device).float()
                    #  打印每个模态的形状
                    #print(f"模态 '{m}' 的形状: {modality_data[m].shape}")

            # ====  progressive data augmentation ====

            max_p=1
            p_aug = min(max_p * (it / (0.6 * total_steps)), max_p)
            if random.random() < p_aug:
                for key in batch:
                    #print(f"模态 '{key}' 的形状: {modality_data[key].shape}")
                    #print(key,"\n")
                    modality_data[key] = augment_sharpen(modality_data[key], ksize=5, sigma=1.0, alpha=1.5)
                    #print(f"模态 '{key}' 的形状: {modality_data[key].shape}")

            # 前向传播
            forward_start = time.time()
            loss, _, _ = model(modality_data)
            forward_time = time.time() - forward_start
            if isinstance(loss, torch.Tensor) and loss.dim() > 0:
                loss = loss.mean()

            # 反向传播
            backward_start = time.time()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            backward_time = time.time() - backward_start

            # learning rate
            warm_up_iter = getattr(cfg.TRAIN, "WARM_UP_STEPS", 1500)
            if it < warm_up_iter:
                optimizer, current_lr = update_lr_warm_up(optimizer, it, warm_up_iter, lr)
            else:
                #lr_scheduler.step()
                current_lr = optimizer.param_groups[0]["lr"]

            # 实时状态显示（每50步）
            if it % 50 == 0:
                gpu_mem = torch.cuda.memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0
                print(f"\n📊 步数 {it} | 损失: {loss.item():.4f} | "
                      f"数据: {data_time:.3f}s | 前向: {forward_time:.3f}s | 反向: {backward_time:.3f}s | "
                      f"GPU内存: {gpu_mem:.1f}GB")

            # Logs
            if it % log_freq == 0:
                logger.info(f"Iter {it}/{total_steps} | Loss {loss.item():.6f} | LR {current_lr:.6e}")
                writer.add_scalar("train/loss", loss.item(), it)
                writer.add_scalar("train/lr", current_lr, it)
                # 添加时间指标
                writer.add_scalar("train/data_time", data_time, it)
                writer.add_scalar("train/forward_time", forward_time, it)
                writer.add_scalar("train/backward_time", backward_time, it)

            # Eval
            if (it + 1) % eval_freq == 0 or it == total_steps - 1:
                print(f"\n🔍 开始验证步骤 {it + 1}...")
                val_loss = evaluate(model, val_loader, it + 1, device, logger, writer, cfg)
                print(f"✅ 验证完成 | 损失: {val_loss:.6f}")

                if val_loss < best_val:
                    best_val = val_loss
                    state = model.state_dict()
                    torch.save({
                        "iteration": it + 1,
                        "model_state_dict": state,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": lr_scheduler.state_dict(),
                        "val_loss": val_loss,
                    }, os.path.join(out_dir, "best_model.pth"))
                    logger.info(f"Saved new best (val={val_loss:.6f})")
                    print(f"💾 保存最佳模型 | 验证损失: {val_loss:.6f}")

        except Exception as e:
            print(f"\n❌ 训练步骤 {it} 出错: {e}")
            logger.error(f"Error at iteration {it}: {e}")
            # 可以选择继续训练或退出
            continue

        # Final save
        if it == total_steps - 1:
            state = model.state_dict()
            torch.save({
                "iteration": it + 1,
                "model_state_dict": state,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": lr_scheduler.state_dict(),
            }, os.path.join(out_dir, "final_model.pth"))
            logger.info(f"Saved final at iter {it + 1}")
            print(f"\n💾 保存最终模型 | 步数: {it + 1}")

    total_time = time.time() - start_time
    print(f"\n🎉 训练完成! 总用时: {total_time:.0f}s ({total_time / 3600:.1f}h)")
    logger.info(f"Training complete! Total time: {total_time:.0f}s")
    writer.close()


if __name__ == "__main__":
    main()
