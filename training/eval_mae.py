"""评估预训练的 Single-Frame Multi-Modal MAE 模型

Usage:
  python eval_mae.py --checkpoint checkpoints/sf_mae/best_model.pth
  python eval_mae.py --checkpoint checkpoints/sf_mae/best_model.pth --config mmMoToken/configs/heatmap_mae.yaml
  python eval_mae.py --checkpoint checkpoints/sf_mae/best_model.pth --split val --num_samples 100
"""

import os
import json
import argparse
import logging
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn
from torch.utils.tensorboard.writer import SummaryWriter

# Data & utils
from mmMoToken.datasets import get_seq_data_loaders
from mmMoToken.configs import get_config
from mmMoToken.utils.visualization import visualize_reconstructions

# Model (single-frame 2D MAE)
from mmMoToken.models.heatmap_mae.multimodal_mae import build_heatmap_mae


@torch.no_grad()
def evaluate_model(model, dataloader, device, logger, writer, cfg, num_samples=None, split='val'):
    """
    在验证集或测试集上评估模型

    Args:
        model: 模型
        dataloader: 数据加载器
        device: 设备
        logger: logger对象
        writer: TensorBoard writer (可选)
        cfg: 配置对象
        num_samples: 评估的样本数量（None表示全部）
        split: 数据集分割名称（用于日志）
    """
    model.eval()

    total_loss = 0.0
    total_batches = 0

    # 每个modality的loss统计
    modality_losses = {modality: [] for modality in cfg.DATASETS.MODALITIES}

    # 重建误差统计
    modality_errors = {modality: {'mse': [], 'mae': [], 'max_error': []}
                       for modality in cfg.DATASETS.MODALITIES}

    logger.info(f"开始评估 {split} 数据集...")
    logger.info(f"数据集大小: {len(dataloader)} batches")
    if num_samples:
        logger.info(f"限制评估样本数: {num_samples}")

    evaluated_samples = 0

    for batch_idx, batch in enumerate(tqdm(dataloader, dynamic_ncols=True, desc=f"评估 {split}")):
        # 如果指定了样本数限制，检查是否达到
        if num_samples and evaluated_samples >= num_samples:
            break

        # Gather modalities
        modality_data = {}
        for modality in cfg.DATASETS.MODALITIES:
            if modality in batch:
                modality_data[modality] = batch[modality].to(device).float()

        if not modality_data:
            logger.warning(f"Batch {batch_idx} 没有找到任何modality数据，跳过")
            continue

        # Forward pass
        loss, _, _ = model(modality_data)
        if isinstance(loss, torch.Tensor) and loss.dim() > 0:
            loss = loss.mean()

        loss_value = float(loss.item())
        total_loss += loss_value
        print("totalloss:",total_loss,"/n")
        total_batches += 1

        # 计算每个modality的loss
        for modality in cfg.DATASETS.MODALITIES:
            if modality in modality_data:
                try:
                    single_mod_data = {modality: modality_data[modality]}
                    mod_loss, _, _ = model(single_mod_data)
                    print("modloss:",mod_loss,"/n")###
                    if isinstance(mod_loss, torch.Tensor) and mod_loss.dim() > 0:
                        mod_loss = mod_loss.mean()
                    modality_losses[modality].append(float(mod_loss.item()))
                except Exception as e:
                    logger.debug(f"无法计算 {modality} 的单独loss: {e}")

        # 计算重建误差
        try:
            recon = model.reconstruct_full(modality_data)
            for modality in cfg.DATASETS.MODALITIES:
                if modality in recon and modality in modality_data:
                    orig = modality_data[modality]
                    recon_mod = recon[modality]

                    if orig.shape == recon_mod.shape:
                        # MSE
                        mse = torch.mean((orig - recon_mod) ** 2).item()
                        modality_errors[modality]['mse'].append(mse)

                        # MAE
                        mae = torch.mean(torch.abs(orig - recon_mod)).item()
                        modality_errors[modality]['mae'].append(mae)

                        # Max error
                        max_err = torch.max(torch.abs(orig - recon_mod)).item()
                        modality_errors[modality]['max_error'].append(max_err)
        except Exception as e:
            logger.debug(f"重建误差计算失败: {e}")

        # 可视化第一个batch的重建结果
        if batch_idx == 0 and writer is not None:
            try:
                recon = model.reconstruct_full(modality_data)
                visualize_reconstructions(
                    writer,
                    0,  # iteration
                    recon,
                    modality_data,
                    masks=None,
                    max_images=4,
                )
                logger.info("已保存重建可视化到 TensorBoard")
            except Exception as e:
                logger.warning(f"重建可视化失败: {e}")

        evaluated_samples += len(list(modality_data.values())[0]) if modality_data else 0

        # 如果达到样本数限制，跳出循环
        if num_samples and evaluated_samples >= num_samples:
            break

    # 计算平均指标
    avg_loss = total_loss / max(1, total_batches)

    # 计算每个modality的平均loss
    avg_modality_losses = {}
    for modality, losses in modality_losses.items():
        if losses:
            avg_modality_losses[modality] = {
                'mean': np.mean(losses),
                'std': np.std(losses),
                'min': np.min(losses),
                'max': np.max(losses),
            }

    # 计算每个modality的重建误差统计
    avg_modality_errors = {}
    for modality, errors in modality_errors.items():
        if errors['mse']:
            avg_modality_errors[modality] = {
                'mse_mean': np.mean(errors['mse']),
                'mse_std': np.std(errors['mse']),
                'mae_mean': np.mean(errors['mae']),
                'mae_std': np.std(errors['mae']),
                'max_error_mean': np.mean(errors['max_error']),
                'max_error_max': np.max(errors['max_error']),
            }

    # 打印结果
    logger.info(f"\n{'=' * 60}")
    logger.info(f"{split} 评估结果")
    logger.info(f"{'=' * 60}")
    logger.info(f"总批次数: {total_batches}")
    logger.info(f"评估样本数: {evaluated_samples}")
    logger.info(f"平均 Loss: {avg_loss:.6f}")

    logger.info(f"\n各 Modality Loss 统计:")
    for modality, stats in avg_modality_losses.items():
        logger.info(f"  {modality:12s}: mean={stats['mean']:.6f}, std={stats['std']:.6f}, "
                    f"min={stats['min']:.6f}, max={stats['max']:.6f}")

    logger.info(f"\n各 Modality 重建误差统计:")
    for modality, stats in avg_modality_errors.items():
        logger.info(f"  {modality:12s}:")
        logger.info(f"    MSE:  {stats['mse_mean']:.6f} ± {stats['mse_std']:.6f}")
        logger.info(f"    MAE:  {stats['mae_mean']:.6f} ± {stats['mae_std']:.6f}")
        logger.info(f"    Max Error: {stats['max_error_mean']:.6f} (max: {stats['max_error_max']:.6f})")

    logger.info(f"{'=' * 60}\n")

    # 保存结果到TensorBoard（如果writer可用）
    if writer is not None:
        writer.add_scalar(f"{split}/loss", avg_loss, 0)
        for modality, stats in avg_modality_losses.items():
            writer.add_scalar(f"{split}/loss_{modality}", stats['mean'], 0)
        for modality, stats in avg_modality_errors.items():
            writer.add_scalar(f"{split}/mse_{modality}", stats['mse_mean'], 0)
            writer.add_scalar(f"{split}/mae_{modality}", stats['mae_mean'], 0)
            writer.add_scalar(f"{split}/max_error_{modality}", stats['max_error_mean'], 0)

    return {
        'avg_loss': avg_loss,
        'total_batches': total_batches,
        'evaluated_samples': evaluated_samples,
        'modality_losses': avg_modality_losses,
        'modality_errors': avg_modality_errors,
    }


def main():
    parser = argparse.ArgumentParser(description="评估预训练的 Single-Frame Multi-Modal MAE 模型")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型checkpoint路径 (例如: checkpoints/sf_mae/best_model.pth)")
    parser.add_argument("--config", type=str, default=None,
                        help="配置文件路径 (默认: 从checkpoint目录自动查找)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train"],
                        help="评估的数据集分割 (default: val)")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="限制评估的样本数量 (None表示全部)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="输出目录 (默认: checkpoint目录下的eval目录)")
    parser.add_argument("--device", type=str, default=None,
                        help="设备 (默认: 自动检测)")
    parser.add_argument("--no_tensorboard", action="store_true",
                        help="禁用TensorBoard日志")

    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  使用设备: {device}")

    # 检查checkpoint文件是否存在
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint文件不存在: {args.checkpoint}")

    checkpoint_dir = os.path.dirname(args.checkpoint)

    # 加载配置
    if args.config:
        config_path = args.config
    else:
        # 尝试从checkpoint目录加载config.json
        config_json_path = os.path.join(checkpoint_dir, "config.json")
        if os.path.isfile(config_json_path):
            # 从config.json读取配置路径（如果有的话）
            with open(config_json_path, 'r') as f:
                config_data = json.load(f)
            # 尝试使用默认路径
            config_path = "mmMoToken/configs/heatmap_mae.yaml"
        else:
            config_path = "mmMoToken/configs/heatmap_mae.yaml"

    cfg = get_config(config_path)

    # 输出目录
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(checkpoint_dir, "eval")
    os.makedirs(output_dir, exist_ok=True)

    # Logger
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("mae_eval")
    fh = logging.FileHandler(os.path.join(output_dir, f"eval_{args.split}.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    # TensorBoard writer
    writer = None
    if not args.no_tensorboard:
        writer = SummaryWriter(os.path.join(output_dir, f"tensorboard_{args.split}"))

    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"配置文件: {config_path}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"数据集分割: {args.split}")

    # 数据加载
    logger.info("加载数据...")
    # 注意: get_seq_data_loaders 返回 (train_loader, val_loader)
    train_loader, val_loader = get_seq_data_loaders(
        model_cfg=cfg,
        device=device,
        experiment_name=None  # 评估时不需要experiment_name
    )

    # 选择对应的dataloader
    if args.split == "val":
        dataloader = val_loader
    elif args.split == "train":
        dataloader = train_loader
    else:
        raise ValueError(f"不支持的数据集分割: {args.split}")

    logger.info(f"{args.split} 数据集大小: {len(dataloader)} batches")

    # 模型构建
    logger.info("构建模型...")
    model = build_heatmap_mae({
        "embed_dim": cfg.MODEL.HEATMAP_MAE.EMBED_DIM,
        "decoder_embed_dim": cfg.MODEL.HEATMAP_MAE.DECODER_EMBED_DIM,
        "num_heads": cfg.MODEL.HEATMAP_MAE.NUM_HEADS,
        "num_layers": cfg.MODEL.HEATMAP_MAE.NUM_LAYERS,
        "num_decoder_layers": getattr(cfg.MODEL.HEATMAP_MAE, "NUM_DECODER_LAYERS", 1),
        "mlp_dim": cfg.MODEL.HEATMAP_MAE.MLP_DIM,
        "dropout": getattr(cfg.MODEL.HEATMAP_MAE, "DROP_RATE", 0.0),
        "mask_ratio": getattr(cfg.TRAIN, "MASK_RATIO", 0.75),
        "modalities": cfg.DATASETS.MODALITIES,
        'img_sizes': {'front': (128, 64), 'side': (128, 64), 'bird': (128, 128), 'doppler': (128, 128)},
        'patch_sizes': {'front': (16, 8), 'side': (16, 8), 'bird': (16, 16), 'doppler': (16, 16)},
    }, cfg=cfg).to(device)

    # 加载checkpoint
    logger.info(f"加载checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        logger.info("成功加载模型权重 (model_state_dict格式)")
        if "iteration" in ckpt:
            logger.info(f"Checkpoint迭代次数: {ckpt['iteration']}")
        if "val_loss" in ckpt:
            logger.info(f"Checkpoint验证loss: {ckpt['val_loss']:.6f}")
    else:
        model.load_state_dict(ckpt, strict=True)
        logger.info("成功加载模型权重 (直接格式)")

    model.eval()

    # 评估
    logger.info(f"开始评估...")
    eval_results = evaluate_model(
        model=model,
        dataloader=dataloader,
        device=device,
        logger=logger,
        writer=writer,
        cfg=cfg,
        num_samples=args.num_samples,
        split=args.split
    )

    # 保存评估结果到JSON
    results_file = os.path.join(output_dir, f"eval_results_{args.split}.json")

    # 转换numpy类型为Python原生类型以便JSON序列化
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj

    serializable_results = convert_to_serializable(eval_results)
    with open(results_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    logger.info(f"评估结果已保存到: {results_file}")

    if writer:
        writer.close()
        logger.info("TensorBoard日志已保存")

    logger.info("评估完成！")


if __name__ == "__main__":
    main()
