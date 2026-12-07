import torch
import torch.nn.functional as F
import os
import numpy as np
def add_gaussian_halo_torch_gaussian(data, threshold=0.15, sigma=1, scale=0.05):
    """
    GPU版本，真正的高斯光晕 + 最大值融合（与原版几乎一致）
    """
    device = data.device
    mask = (data > threshold).float()

    ksize = int(6 * sigma + 1)
    pad = ksize // 2
    ax = torch.linspace(-(ksize // 2), ksize // 2, ksize, device=device)
    xx, yy = torch.meshgrid(ax, ax, indexing='xy')
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / kernel.max()
    kernel = kernel.view(1, 1, ksize, ksize)

    # 扩展 mask 维度为 (N, 1, H, W)
    mask = mask.unsqueeze(1)
    mask_padded = F.pad(mask, (pad, pad, pad, pad), mode='reflect')

    # 卷积生成高斯光晕
    #halo = F.conv2d(mask, kernel, padding=ksize//2)
    #halo = scale * (halo / halo.max())
    halo = F.conv2d(mask_padded, kernel)
    halo = scale * torch.clamp(halo, 0, 1)
    halo = halo.squeeze(1)
    result = torch.clamp(data + halo, 0., 1.)
    return result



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
                    processed = add_gaussian_halo_torch_gaussian(data_torch, threshold=0.5, sigma=2, scale=0.05)
                    np.save(dst_path, processed.cpu().numpy())
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            else:
                #  其他文件原样复制
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")


if __name__ == "__main__":
    #process_all_files("../MoSh", "../MoSh_peakgaussian1")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/ACCAD", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/ACCAD_peakgaussian")
    '''process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/GRAB/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/GRAB_peakgaussian")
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
