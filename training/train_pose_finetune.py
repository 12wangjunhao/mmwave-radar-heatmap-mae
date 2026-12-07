"""
Stage 1.5 -> Pose 3D Fine-tuning Script
将原来的热力图监督改为融合四模态后直接回归 3D 关键点
"""

import os
import json
import argparse
import logging
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.adamw import AdamW
from torch.utils.tensorboard.writer import SummaryWriter
import torch.nn.functional as F

from mmMoToken.datasets import get_seq_data_loaders
from mmMoToken.configs import get_config
from mmMoToken.models.heatmap_mae.multimodal_mae import build_heatmap_mae
from mmMoToken.utils.pose_utils import eval_pose

def update_lr_warm_up(optimizer, nb_iter, warm_up_iter, lr):
    current_lr = lr * (nb_iter + 1) / (warm_up_iter + 1)
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr
    return optimizer, current_lr

def cycle(dataloader):
    while True:
        for data in dataloader:
            yield data

@torch.no_grad()
def evaluate_pose(model, dataloader, iteration, device, logger, writer, cfg):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    mpjpe_acc = 0.0
    pa_acc = 0.0
    n_frames_eval = 0

    criterion = nn.MSELoss()

    for batch in tqdm(dataloader, desc=f"Eval Iter {iteration}", dynamic_ncols=True):
        # Prepare inputs
        modality_data = {}
        has_input = False
        for m in cfg.DATASETS.MODALITIES:
            if m in batch:
                # Flatten [B, T, H, W] -> [B*T, 1, H, W]
                x = batch[m].to(device).float()
                if x.dim() == 4: # [B, T, H, W]
                    B_sz, T, H, W = x.shape
                    x = x.reshape(B_sz * T, 1, H, W)
                modality_data[m] = x
                has_input = True

        if not has_input:
            continue

        # Prepare Targets (prefer 'joints', fallback to 'joints_3d')
        if ('joints' not in batch) and ('joints_3d' not in batch):
            continue
        gt_key = 'joints' if 'joints' in batch else 'joints_3d'
        joints = batch[gt_key].to(device).float()  # [B, T, K, 3]
        B_sz, T, K, C = joints.shape
        targets = joints.reshape(B_sz * T, K, C)   # [B*T, K, 3]

        # Forward -> 3D keypoints
        preds = model.forward_pose3d(modality_data)  # [B*T, K, 3]
        # [Fix] 解决维度不匹配问题 (52 vs 25)
        # 如果模型预测的关节数多于目标关节数，截取前 N 个
        if preds.shape[1] != targets.shape[1]:
            # 打印一次 log 确认 (可选)
            # print(f"Slicing preds from {preds.shape[1]} to {targets.shape[1]}")
            preds = preds[:, :targets.shape[1], :]

        loss = criterion(preds, targets)
        total_loss += loss.item()
        total_batches += 1

        # Metrics: MPJPE / PA-MPJPE (mm), root-aligned by joint 0
        try:
            preds_bt = preds.view(B_sz, T, K, C)
            targets_bt = joints.view(B_sz, T, K, C)
            for t in range(T):
                pred_frame = preds_bt[:, t] - preds_bt[:, t, [0]]
                gt_frame = targets_bt[:, t] - targets_bt[:, t, [0]]
                mpjpe_mm, pa_mpjpe_mm = eval_pose(pred_frame, gt_frame)  # (B,), in mm
                mpjpe_acc += float(np.mean(mpjpe_mm))
                pa_acc += float(np.mean(pa_mpjpe_mm))
                n_frames_eval += 1
        except Exception as _:
            pass

    avg_loss = total_loss / max(1, total_batches)
    logger.info(f"Validation Pose3D Loss: {avg_loss:.6f}")
    writer.add_scalar("val/pose3d_loss", avg_loss, iteration)
    if n_frames_eval > 0:
        avg_mpjpe_mm = mpjpe_acc / n_frames_eval
        avg_pa_mpjpe_mm = pa_acc / n_frames_eval
        logger.info(f"Validation MPJPE: {avg_mpjpe_mm:.2f} mm | PA-MPJPE: {avg_pa_mpjpe_mm:.2f} mm")
        writer.add_scalar("val/mpjpe_mm", avg_mpjpe_mm, iteration)
        writer.add_scalar("val/pa_mpjpe_mm", avg_pa_mpjpe_mm, iteration)
    model.train() # Return to train mode
    return avg_loss

def main():
    parser = argparse.ArgumentParser(description="Stage 1.5: Pose 3D Fine-tuning")
    parser.add_argument("--name", type=str, required=True, help="Experiment name")
    parser.add_argument("--config", type=str, default="mmMoToken/configs/mae_pose_finetune.yaml")
    parser.add_argument("--pretrained", type=str, required=True, help="Path to Stage 1 best_model.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  using device: {device}")

    cfg = get_config(args.config)

    # Setup Output
    out_dir = os.path.join("checkpoints", args.name)
    os.makedirs(out_dir, exist_ok=True)

    # Logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("pose_finetune")
    fh = logging.FileHandler(os.path.join(out_dir, "training.log"))
    logger.addHandler(fh)
    writer = SummaryWriter(out_dir)
    logger.info(f"Configuration:\n{cfg}")

    # Data
    logger.info("Loading Data...")
    # Assuming datasets return batches with joints_3d
    train_loader, val_loader = get_seq_data_loaders(model_cfg=cfg, device=device, experiment_name=args.name)
    train_it = cycle(train_loader)

    # Model
    logger.info("Building Model...")
    model = build_heatmap_mae({
        "embed_dim":          cfg.MODEL.HEATMAP_MAE.EMBED_DIM,
        "decoder_embed_dim":  cfg.MODEL.HEATMAP_MAE.DECODER_EMBED_DIM,
        "num_heads":          cfg.MODEL.HEATMAP_MAE.NUM_HEADS,
        "num_layers":         cfg.MODEL.HEATMAP_MAE.NUM_LAYERS,
        "num_decoder_layers": getattr(cfg.MODEL.HEATMAP_MAE, "NUM_DECODER_LAYERS", 1),
        "mlp_dim":            cfg.MODEL.HEATMAP_MAE.MLP_DIM,
        "dropout":            getattr(cfg.MODEL.HEATMAP_MAE, "DROP_RATE", 0.0),
        "mask_ratio":         0.0, # No mask for pose
        "modalities":         cfg.DATASETS.MODALITIES,
        "use_pose3d_head":    True,
        # Using fixed sizes from code context
        'img_sizes': {'front': (128,64), 'side': (128,64), 'bird': (128,128), 'doppler': (128,128)},
        'patch_sizes': {'front': (16,8), 'side': (16,8), 'bird': (16,16), 'doppler': (16,16)},
    }, cfg=cfg).to(device)

    # Load Pretrained (Stage 1)
    logger.info(f"Loading pretrained weights from {args.pretrained}")
    if os.path.isfile(args.pretrained):
        ckpt = torch.load(args.pretrained, map_location=device)
        state = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        msg = model.load_state_dict(state, strict=False)
        # 过滤掉新引入的 pose3d_head 的缺失权重提示（预期随机初始化）
        missing_filtered = [k for k in msg.missing_keys if not k.startswith("pose3d_head.")]
        unexpected_filtered = list(msg.unexpected_keys) if hasattr(msg, "unexpected_keys") else []
        if missing_filtered or unexpected_filtered:
            logger.info(f"Loaded with missing(non-pose3d)={len(missing_filtered)}, unexpected={len(unexpected_filtered)}")
            if missing_filtered:
                logger.debug(f"Missing (non-pose3d): {missing_filtered}")
            if unexpected_filtered:
                logger.debug(f"Unexpected: {unexpected_filtered}")
        else:
            logger.info("Pretrained weights loaded (pose3d head initialized randomly).")
    else:
        logger.error(f"Checkpoint not found: {args.pretrained}")
        return

    # Optimizer (Reset)
    lr = 1e-4 # Standard fine-tuning LR
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Training Loop
    total_steps = 20000 # Adjust as needed
    log_freq = 50
    eval_freq = 500

    criterion = nn.MSELoss()

    model.train()
    logger.info("Starting Stage 1.5 Pose3D Finetuning...")

    best_val = float('inf')

    for it in range(total_steps):
        try:
            batch = next(train_it)
        except StopIteration:
            train_it = cycle(train_loader)
            batch = next(train_it)

        # Prepare Inputs
        modality_data = {}
        has_input = False
        for m in cfg.DATASETS.MODALITIES:
            if m in batch:
                x = batch[m].to(device).float()
                if x.dim() == 4:
                    B, T, H, W = x.shape
                    x = x.reshape(B*T, 1, H, W)
                modality_data[m] = x
                has_input = True

        if not has_input:
            continue

        # Prepare Targets (prefer 'joints', fallback to 'joints_3d')
        if ('joints' not in batch) and ('joints_3d' not in batch):
            continue
        gt_key = 'joints' if 'joints' in batch else 'joints_3d'
        joints = batch[gt_key].to(device).float()  # [B, T, K, 3]
        B, T, K, C = joints.shape
        targets = joints.reshape(B*T, K, C)        # [B*T, K, 3]

        # Forward
        preds = model.forward_pose3d(modality_data)  # [B*T, K, 3]
        # [Fix] 解决维度不匹配问题 (52 vs 25)
        # 如果模型预测的关节数多于目标关节数，截取前 N 个
        if preds.shape[1] != targets.shape[1]:
            #print(preds.shape[1])
            #print(targets.shape[1])
            # 打印一次 log 确认 (可选)
            # print(f"Slicing preds from {preds.shape[1]} to {targets.shape[1]}")
            preds = preds[:, :targets.shape[1], :]
        loss = criterion(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if it % log_freq == 0:
            logger.info(f"Iter {it}/{total_steps} | Pose3D Loss {loss.item():.6f}")
            writer.add_scalar("train/pose3d_loss", loss.item(), it)

        if (it + 1) % eval_freq == 0:
            val_loss = evaluate_pose(model, val_loader, it+1, device, logger, writer, cfg)
            if val_loss < best_val:
                best_val = val_loss
                best_path = os.path.join(out_dir, "pose3d_finetune_best.pth")
                state = {
                    'iteration': it+1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss
                }
                torch.save(state, best_path)

                # Additionally save encoder-only weights for downstream Stage 2
                encoder_state = {
                    k: v for k, v in state['model_state_dict'].items()
                    if not k.startswith("pose3d_head.")
                }
                encoder_path = os.path.join(out_dir, "pose3d_finetune_best_encoder.pth")
                torch.save({
                    'iteration': it+1,
                    'model_state_dict': encoder_state,
                    'val_loss': val_loss
                }, encoder_path)
                logger.info(f"Saved best Pose3D model (val_loss={val_loss:.6f}) and encoder-only checkpoint.")

    logger.info("Pose3D Finetuning Complete.")
    writer.close()

if __name__ == "__main__":
    main()
