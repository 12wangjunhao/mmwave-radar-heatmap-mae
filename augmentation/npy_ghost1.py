from random import random
import os
import numpy as np
import shutil

# ====== 处理函数 ======
def ghost_shift_batch_energy_additive(energy_batch, shift=3, base_decay=0.7, threshold=0.4):
    """
    批量重影效果 (输入输出均为能量数组)，采用叠加逻辑:
    - 输入: (N, H, W)，范围 [-1,1]
    - 输出: (N, H, W)，范围 [-1,1]

    参数:
    energy_batch (ndarray): (N,H,W) 输入能量，范围 [-1,1]
    max_shift (int): 最大偏移像素
    base_decay (float): 衰减因子
    intensity (float): 高能量像素产生重影的概率因子
    """
    N, H, W = energy_batch.shape

    # 归一化到 [0,1]
    energy_batch_norm = energy_batch
    energy_batch_norm = np.clip(energy_batch_norm, 0, 1)

    output_batch = np.zeros_like(energy_batch_norm, dtype=np.float32)

    for i in range(N):
        energy = energy_batch_norm[i]
        output_energy = energy.copy()

        # Step 1: 生成 mask
        prob = energy
        #cons_vals = np.full_like(energy, threshold)
        cons_vals = threshold
        mask = cons_vals < prob

        ys, xs = np.where(mask)
        if len(xs) > 0:
            shifts = shift
            target_xs = xs + shifts
            target_ys = ys

            # 边界过滤
            valid = target_xs < W
            xs, ys, shifts = xs[valid], ys[valid], shifts
            target_xs, target_ys = target_xs[valid], target_ys[valid]

            ghost_energy = energy[ys, xs] * (base_decay ** shifts)

            np.add.at(output_energy, (target_ys, target_xs), ghost_energy)

        output_batch[i] = np.clip(output_energy, 0, 1)


    return output_batch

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

            if file.endswith("front.npy"):
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")
            elif file.endswith(".npy"):
                #  处理 npy 文件
                try:
                    data = np.load(src_path)
                    processed = ghost_shift_batch_energy_additive(data, shift=8, base_decay=0.85, threshold=0.1)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f"⚠ 处理失败 {src_path}: {e}")
            else:
                #  其他文件原样复制
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")


if __name__ == "__main__":
    process_all_files("data/real/heatmaps", "data/real/aug_heatmaps/ghost")
    '''
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/ACCAD", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/ACCAD_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/GRAB/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/GRAB_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/SFU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/SFU_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_Limits/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_Limits_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/DFaust_67/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/DFaust_67_ghostghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/EKUT/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/EKUT_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_HDM05/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_HDM05_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Eyes_Japan_Dataset/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Eyes_Japan_Dataset_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/CMU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/CMU_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BioMotionLab_NTroje/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BioMotionLab_NTroje_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Transitions_mocap/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Transitions_mocap_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/TotalCapture/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/TotalCapture_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BMLmovi/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BMLmovi_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_mosh/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_mosh_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/HumanEva/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/HumanEva_ghost")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/KIT/KIT", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/KIT_ghost")
'''
