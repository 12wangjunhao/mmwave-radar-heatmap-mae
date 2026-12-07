import os
import numpy as np
import shutil

# ====== 你的处理函数 ======
def random_percentage_change_batch(imgs: np.ndarray, low: float = 0.9, high: float = 1.1, threshold: float = 0.3, mode: int = 1) -> np.ndarray:
    """
    对批量灰度图 (N,H,W) 进行随机比例增强
    像素值范围 [-1,1]

    Args:
        imgs: numpy 数组，shape [N,H,W]
        low: 最小比例因子
        high: 最大比例因子
        threshold: 能量阈值，仅 mode=3 使用
        mode: 三种随机增强方法
            1 - 每个像素单独随机化
            2 - 整张图每个像素使用同一随机因子
            3 - 仅对高于 threshold 的像素单独随机化

    Returns:
        numpy 数组，shape 与输入一致，范围 [-1,1]
    """
    imgs = imgs.astype(np.float32)
    out = np.empty_like(imgs)

    for i in range(imgs.shape[0]):
        img = imgs[i]

        if mode == 1:
            # 方法1：每个像素单独随机化
            factors = np.random.uniform(low, high, size=img.shape)
            out[i] = img * factors

        elif mode == 2:
            # 方法2：整张图使用同一随机因子
            factor = np.random.uniform(low, high)
            out[i] = img * factor

        elif mode == 3:
            # 方法3：仅对高于 threshold 的像素单独随机化
            factors = np.ones_like(img)
            mask = img > threshold
            factors[mask] = np.random.uniform(low, high, size=np.sum(mask))
            out[i] = img * factors

        else:
            raise ValueError("mode 必须为 1, 2, 或 3")

    # 限制范围 [-1,1]
    out = np.clip(out, 0., 1.)
    return out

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
                    processed = random_percentage_change_batch(data,low=0.90,high=1.10, threshold=0.3, mode=3)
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
                      "data/real/if_signal_sim/heatmap_percentage/")
    #process_all_files("data/real/heatmaps", "data/real/aug_heatmaps/percentage_3")
    '''
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/ACCAD", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/ACCAD_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/GRAB/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/GRAB_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/SFU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/SFU_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_Limits/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_Limits_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/DFaust_67/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/DFaust_67_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/EKUT/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/EKUT_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_HDM05/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_HDM05_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Eyes_Japan_Dataset/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Eyes_Japan_Dataset_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/CMU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/CMU_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BioMotionLab_NTroje/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BioMotionLab_NTroje_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Transitions_mocap/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Transitions_mocap_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/TotalCapture/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/TotalCapture_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BMLmovi/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BMLmovi_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_mosh/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_mosh_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/HumanEva/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/HumanEva_percentage")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/KIT/KIT", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/KIT_percentage")
'''
