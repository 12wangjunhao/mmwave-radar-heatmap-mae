import numpy as np
import cv2
import os
import shutil


# ====== 处理函数 ======
def gaussian_blur_batch(imgs: np.ndarray, ksize=5, sigma=1.0) -> np.ndarray:
    """
    对一批单通道灰度图进行高斯模糊
    :param imgs: numpy 数组，形状 [N, H, W]，像素范围任意
    :param ksize: 卷积核大小（必须是奇数，如3,5,7）
    :param sigma: 高斯模糊标准差
    :return: 模糊后的 numpy 数组，形状与输入一致
    """
    assert ksize % 2 == 1, "卷积核大小必须是奇数"

    blurred_imgs = np.empty_like(imgs)
    for i in range(imgs.shape[0]):
        # 注意：cv2.GaussianBlur 接受 uint8 或 float32
        img_float = imgs[i].astype(np.float32)
        blurred = cv2.GaussianBlur(img_float, (ksize, ksize), sigma)
        blurred_imgs[i] = blurred
    return blurred_imgs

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
                    processed = gaussian_blur_batch(data, ksize=5, sigma=0.8)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            else:
                #  其他文件原样复制
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")


if __name__ == "__main__":
    #process_all_files("data/real/heatmaps", "data/real/aug_heatmaps/blu2")
    process_all_files("data/real/if_signal_real/a2/sequence", "data/real/if_signal_real/a2_blur")
    '''
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/ACCAD", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/ACCAD_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/GRAB/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/GRAB_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/SFU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/SFU_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_Limits/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_Limits_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/DFaust_67/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/DFaust_67_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/EKUT/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/EKUT_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_HDM05/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_HDM05_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Eyes_Japan_Dataset/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Eyes_Japan_Dataset_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/CMU/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/CMU_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BioMotionLab_NTroje/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BioMotionLab_NTroje_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/Transitions_mocap/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/Transitions_mocap_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/TotalCapture/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/TotalCapture_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/BMLmovi/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/BMLmovi_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/MPI_mosh/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/MPI_mosh_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/HumanEva/sequence", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/HumanEva_gaussian_blur")
    process_all_files("data/sim/AMASS/AMASS_data_neutral/4_3D_heatmap/KIT/KIT", "data/sim/AMASS/AMASS_data_neutral/4_aug_heatmap/KIT_gaussian_blur")
'''
