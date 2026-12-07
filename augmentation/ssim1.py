import numpy as np
from skimage.metrics import structural_similarity as ssim


def eval_npy_ssim(file_path1, file_path2):
    # 1. 加载数据
    # 假设数据格式是 (N, H, W)
    data1 = np.load(file_path1)
    data1 = data1[0:2999,:,:]
    #data1 = data1.reshape(1, *data1.shape)
    data2 = np.load(file_path2)
    data2 = data2[0:2999,:,:]
    #data2 = data2.reshape(1, *data2.shape)

    # 2. 基础检查
    if data1.shape != data2.shape:
        print(f"错误: 两个文件形状不一致! {data1.shape} vs {data2.shape}")
        return

    N, H, W = data1.shape
    print(f"正在比较 {N} 张图像, 尺寸: {H}x{W}...")

    # 3. 确定数据范围 (Data Range)
    # 自动推断：如果最大值超过 1，假设是 0-255，否则是 0-1
    max_val = max(data1.max(), data2.max())
    dr = 255 if max_val > 1.1 else 1.0
    print(f"检测到数据范围: {dr} (Max value: {max_val:.2f})")

    # 4. 循环计算每一张图的 SSIM
    ssim_scores = []

    for i in range(N):
        img1 = data1[i]
        img2 = data2[i]

        # calculate ssim
        # channel_axis=None 表示输入是灰度图 (H, W)
        score = ssim(img1, img2, data_range=dr, channel_axis=None)
        ssim_scores.append(score)

        # 可选：打印每张图的进度
        # if i % 100 == 0:
        #     print(f"Processing {i}/{N}...")

    # 5. 计算平均值
    avg_ssim = np.mean(ssim_scores)
    print(f"\nResults:")
    print(f"  Total Images: {N}")
    print(f"  Average SSIM: {avg_ssim:.4f}")

    return avg_ssim


import numpy as np


def eval_npy_psnr_fast(file_path1, file_path2):
    # 1. 加载数据
    data1 = np.load(file_path1)[0:2999]
    data2 = np.load(file_path2)[0:2999]

    if data1.shape != data2.shape:
        print(f"Shape mismatch: {data1.shape} vs {data2.shape}")
        return

    # 2. 确定数据范围
    max_val = max(data1.max(), data2.max())
    dr = 255.0 if max_val > 1.1 else 1.0

    # 3. 批量计算 MSE (Mean Squared Error)
    # axis=(1, 2) 表示在 (H, W) 维度上求平均，保留 N 维度
    # data1 - data2 会自动广播计算差值
    mse = np.mean((data1.astype(np.float64) - data2.astype(np.float64)) ** 2, axis=(1, 2))

    # 4. 处理 MSE 为 0 的情况 (避免除以 0)
    # 如果 MSE 为 0，说明图片完全一样，PSNR 应为无穷大。
    # 这里我们将 0 替换为一个极小值，或者在最后单独处理
    mse[mse == 0] = 1e-10

    # 5. 批量计算 PSNR
    # 公式：10 * log10(MAX^2 / MSE)
    psnr_scores = 10 * np.log10((dr ** 2) / mse)

    avg_psnr = np.mean(psnr_scores)

    #print(f"Fast PSNR Result:")
    print(f"  Total Images: {len(data1)}")
    print(f"  Range: {dr}")
    print(f"  Avg PSNR: {avg_psnr:.4f} dB")

    return avg_psnr
# --- 使用方式 ---
#file_path1 = "data/real/if_signal_real/a2/sequence/sequence_000000/bird.npy"
file_path1 = "data/real/if_signal_real/a2_blur2+sharpen2/sequence_000000/bird.npy"
file_path2 = "data/real/if_signal_sim/heatmap_b2+s2+histogram/sequence_000001/bird.npy"
eval_npy_ssim(file_path1, file_path2)
eval_npy_psnr_fast(file_path1, file_path2)
