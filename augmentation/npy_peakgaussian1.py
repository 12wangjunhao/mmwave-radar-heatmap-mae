
import os
import numpy as np
import shutil

# ====== 处理函数 ======
def add_gaussian_halo(data, threshold=0.15, sigma=1, scale=0.05):
    """
    在高能量像素点周围添加低能量高斯分布
    :param data: numpy数组 (N,H,W)，范围[-1,1]
    :param threshold: 能量阈值，大于该值的像素被认为是高能量点
    :param sigma: 高斯分布标准差，决定光晕扩散范围
    :param scale: 高斯强度缩放因子 (0~1)，决定光晕能量
    :return: numpy数组 (N,H,W)，添加光晕后的数据
    """
    N, H, W = data.shape
    result = data.copy()

    # 创建高斯核
    ksize = int(6 * sigma + 1)
    ax = np.linspace(-(ksize // 2), ksize // 2, ksize)
    xx, yy = np.meshgrid(ax, ax)
    gaussian_kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    gaussian_kernel /= gaussian_kernel.max()  # 归一化到 [0,1]

    # 遍历 batch
    for i in range(N):
        # 创建当前样本的噪声累积数组
        noise_accumulator = np.zeros((H, W))

        mask = data[i] > threshold
        ys, xs = np.where(mask)

        for (y, x) in zip(ys, xs):
            y1 = max(0, y - ksize // 2)
            y2 = min(H, y + ksize // 2 + 1)
            x1 = max(0, x - ksize // 2)
            x2 = min(W, x + ksize // 2 + 1)

            gy1 = ksize // 2 - (y - y1)
            gy2 = gy1 + (y2 - y1)
            gx1 = ksize // 2 - (x - x1)
            gx2 = gx1 + (x2 - x1)

            # 创建临时噪声patch
            patch_noise = np.zeros((y2 - y1, x2 - x1))
            gpatch = gaussian_kernel[gy1:gy2, gx1:gx2]

            #  保证大小一致
            if patch_noise.shape == gpatch.shape:
                patch_noise = scale * gpatch

                # 在噪声累积器中取最大值
                noise_accumulator[y1:y2, x1:x2] = np.maximum(
                    noise_accumulator[y1:y2, x1:x2],
                    patch_noise
                )

        # 所有峰值点处理完成后，一次性叠加到结果中
        result[i] += noise_accumulator

    result = np.clip(result, 0., 1.)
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
                    processed = add_gaussian_halo(data, threshold=0.3, sigma=2, scale=0.05)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            else:
                #  其他文件原样复制
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")


if __name__ == "__main__":
    process_all_files("../MoSh", "../MoSh_peakgaussian1")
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
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/KIT/KIT", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/KIT_peakgaussian")
