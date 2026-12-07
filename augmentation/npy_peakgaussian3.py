import torch
import torch.nn.functional as F
import os
import numpy as np
def add_gaussian_halo_torch_max_add(data, threshold=0.15, sigma=1, scale=0.05):
    """
    GPU版：
    - 每个大于阈值的点生成高斯光晕
    - 光晕重叠区域取最大值
    - 最后叠加到原图上
    """
    device = data.device
    mask = (data > threshold).float().unsqueeze(1)  # (N,1,H,W)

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
    result = torch.clamp(data + halo_scaled.squeeze(1), 0., 1.)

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
                    processed = add_gaussian_halo_torch_max_add(data_torch, threshold=0.4, sigma=1, scale=0.03)
                    np.save(dst_path, processed.cpu().numpy())
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            else:
                #  其他文件原样复制
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")


if __name__ == "__main__":
    #process_all_files("data/real/heatmaps", "data/real/aug_heatmaps/peakgaussian")
    process_all_files("data/real/if_signal_sim/heatmap/sequence",
                      "data/real/if_signal_sim/heatmap_peakgaussian/")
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
