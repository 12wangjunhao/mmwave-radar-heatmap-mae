import os
import numpy as np
import shutil

# ====== 处理函数 ======
def add_gaussian_noise_gray(imgs: np.ndarray, sigma=0.03, percentage=False) -> np.ndarray:
    """
    给单通道灰度图 batch 加高斯噪声
    :param imgs: numpy 数组，形状 [N, H, W]，像素范围 [-1, 1]
    :param sigma: 噪声强度 (float)，如果 percentage=True，则每张图随机选择强度
    :param percentage: True 表示每张图使用随机噪声强度
    :return: 加噪后的 numpy 数组，形状与输入一致，范围 [-1, 1]
    """
    noisy_imgs = np.empty_like(imgs)

    for i in range(imgs.shape[0]):  # 遍历每张图
        sigma_i = np.random.uniform(0, sigma) if percentage else sigma
        noise = np.random.randn(*imgs[i].shape) * sigma_i  # [H, W]
        noisy_imgs[i] = imgs[i] + noise

    # 保证像素仍然在 [-1, 1]
    noisy_imgs = np.clip(noisy_imgs, 0., 1.)
    return noisy_imgs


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
                    processed = add_gaussian_noise_gray(data, sigma=0.02, percentage=True)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f"⚠ 处理失败 {src_path}: {e}")
            else:
                #  其他文件原样复制
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")


if __name__ == "__main__":
    process_all_files("data/real/if_signal_sim/heatmap/sequence",
                      "data/real/if_signal_sim/heatmap_noise/")
    #process_all_files("data/real/heatmaps", "data/real/aug_heatmaps/noise/")
    '''
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/ACCAD", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/ACCAD_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/GRAB/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/GRAB_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/SFU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/SFU_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_Limits/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_Limits_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/DFaust_67/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/DFaust_67_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/EKUT/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/EKUT_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_HDM05/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_HDM05_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Eyes_Japan_Dataset/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Eyes_Japan_Dataset_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/CMU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/CMU_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BioMotionLab_NTroje/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BioMotionLab_NTroje_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Transitions_mocap/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Transitions_mocap_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/TotalCapture/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/TotalCapture_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BMLmovi/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BMLmovi_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_mosh/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_mosh_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_mosh/HumanEva", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/HumanEva_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/KIT/KIT", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/KIT_gaussian_noise")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/HumanEva/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/HumanEva_gaussian_noise")
'''
