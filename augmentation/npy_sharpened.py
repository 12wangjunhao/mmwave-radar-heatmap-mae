import torch
import torch.nn.functional as F
import os
import numpy as np


def augment_sharpen(x, ksize=5, sigma=1.0, alpha=1.5):
    """
    对热图批次进行锐化增强，修复了边缘伪影问题。
    """
    orig_shape = x.shape

    # ---- 自动升维，统一成 (B, L, H, W) ----
    if x.ndim == 2:  # (H, W)
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 3:  # (L, H, W)
        x = x.unsqueeze(0)
    elif x.ndim == 4:  # (B, L, H, W)
        pass
    else:
        raise ValueError(f"Unsupported shape {orig_shape}")

    B, L, H, W = x.shape
    device = x.device

    # --- 第一步：制造一个模糊版本 ---

    # 1. 生成高斯核
    ax = torch.arange(ksize, device=device) - ksize // 2
    xx, yy = torch.meshgrid(ax, ax, indexing='xy')
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, ksize, ksize)

    # 2. 【核心修改】先进行 Padding，再卷积
    # 使用 'reflect' (镜像) 模式填充，避免边缘被 0 拉低
    pad_size = ksize // 2
    x_reshaped = x.reshape(B * L, 1, H, W)

    # F.pad 参数顺序是 (Left, Right, Top, Bottom)
    x_padded = F.pad(x_reshaped, (pad_size, pad_size, pad_size, pad_size), mode='reflect')

    # 3. 卷积 (注意这里 padding=0，因为我们已经手动 pad 过了)
    blurred = F.conv2d(x_padded, kernel, padding=0)
    blurred = blurred.reshape(B, L, H, W)

    # --- 第二步：执行锐化公式 ---
    detail = x - blurred
    sharpened = x + alpha * detail

    # --- 第三步：后处理 ---
    # 限制范围，防止溢出。如果你的热图不是 0-1 范围，请调整 max 值
    sharpened = torch.clamp(sharpened, min=0.0, max=1.0)
    sharpened = sharpened.view(orig_shape)

    return sharpened



# ====== 主处理逻辑 ======
def process_all_files(src_root="MoSh", dst_root="MoSh_gaussiannoise"):
    """
    遍历 MoSh 下所有 sequence 文件夹：
    - .npy 文件：经过函数处理后保存
    - 其他文件 (.pt 等)：原样复制
    """
    for root, _, files in os.walk(src_root):
        for file in files:
            src_path = os.path.join(root, file)
            relative_path = os.path.relpath(src_path, src_root)
            dst_path = os.path.join(dst_root, relative_path)

            os.makedirs(os.path.dirname(dst_path), exist_ok=True)

            if file.endswith(".npy"):
                #  处理 npy 文件
                try:
                    data = np.load(src_path)
                    data_torch = torch.from_numpy(data).to('cuda')
                    processed = augment_sharpen(data_torch, ksize=5, sigma=0.8, alpha=1.5)
                    np.save(dst_path, processed.cpu().numpy())
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            else:
                #  其他文件原样复制
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")


if __name__ == "__main__":
    #process_all_files("data/real/aug_heatmaps/blu2", "data/real/aug_heatmaps/blur2+sharpen2")
    process_all_files("data/real/if_signal_real/a2_blur", "data/real/if_signal_real/a2_blur2+sharpen2")
    #process_all_files("data/real/if_signal_sim/heatmap/sequence",
    #                  "data/real/if_signal_sim/heatmap_sharpen/")
    '''
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/ACCAD", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/ACCAD_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/GRAB/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/GRAB_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/SFU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/SFU_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_Limits/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_Limits_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/DFaust_67/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/DFaust_67_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/EKUT/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/EKUT_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_HDM05/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_HDM05_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Eyes_Japan_Dataset/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Eyes_Japan_Dataset_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/CMU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/CMU_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BioMotionLab_NTroje/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BioMotionLab_NTroje_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Transitions_mocap/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Transitions_mocap_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/TotalCapture/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/TotalCapture_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BMLmovi/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BMLmovi_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_mosh/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_mosh_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/HumanEva/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/HumanEva_peakgaussian")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/KIT/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/KIT_peakgaussian")
'''
