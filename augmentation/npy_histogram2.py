import os
import numpy as np
import shutil
#用模板图
def gen(src, bins=1024):
    flat = src.ravel()
    # 计算直方图
    hist, bin_edges = np.histogram(flat, bins, range=(0, 1), density=True)
    # 计算CDF
    target_cdf = np.cumsum(hist)
    target_cdf /= target_cdf[-1]  # 归一化到 [0,1]
    return bin_edges[:-1], target_cdf

def generate_target_histogram(num_bins=1024, mode="uniform"):
    """
    生成目标直方图和 CDF

    参数:
    - num_bins: 直方图的bin数量
    - mode: 分布类型，可选 ["uniform", "normal", "bimodal"]

    返回:
    - bin_edges: bin边界
    - target_cdf: 目标CDF数组
    """
    if mode == "uniform":
        # 均匀分布
        hist = np.ones(num_bins)
    elif mode == "normal":
        # 正态分布 (均值在中间, 方差调节宽度)
        x = np.linspace(-1, 1, num_bins)
        hist = np.exp(-0.5 * x ** 2)
    elif mode == "bimodal":
        # 双峰分布
        x = np.linspace(-3, 3, num_bins)
        hist = np.exp(-0.5 * (x - 1.5) ** 2) + np.exp(-0.5 * (x + 1.5) ** 2)
    elif mode == "low_to_high":
        # 低值区概率大, 高值区概率小 (指数衰减分布)
        x = np.linspace(0, 1, num_bins)
        decay_rate = 10.0  # 控制衰减速度, 越大衰减越快
        hist = np.exp(-decay_rate * x)
    else:
        raise ValueError("未知模式, 请选择 uniform, normal 或 bimodal")

    hist = hist / hist.sum()  # 归一化
    target_cdf = np.cumsum(hist)
    bin_edges = np.linspace(0, 1, num_bins)  # 数据范围在 0 到 1
    print(bin_edges,target_cdf)
    return bin_edges, target_cdf

# ====== 处理函数 ======
def histogram_match_with_target(data, bin_edges, target_cdf, threshold=0):
    """
    将输入数据的每一帧匹配到目标直方图（只对非零像素做匹配）

    参数:
    - data: numpy数组 (N, H, W)，取值范围[0,1]
    - bin_edges: 模板直方图的bin边界
    - target_cdf: 模板直方图的CDF
    - threshold: 忽略低于此阈值的像素（通常为0）

    返回:
    - matched: 匹配后的数据 (与data同shape)
    """
    # 确保输入是float类型并在[0,1]范围
    data = np.clip(data.astype(np.float32), 0, 1)
    N, H, W = data.shape
    matched = np.zeros_like(data)

    for i in range(N):
        img = data[i]
        mask = img >= threshold  # 只处理非零像素
        if not np.any(mask):
            matched[i] = img  # 跳过全零帧
            continue

        flat = img[mask].ravel()

        # 计算当前帧的输入CDF
        #src_hist, src_bins = np.histogram(flat, bins=len(bin_edges), range=(0, 1), density=True)
        src_hist, src_bins = np.histogram(flat, bins=len(np.unique(flat)), range=(0, 1), density=True)
        src_cdf = np.cumsum(src_hist) / np.sum(src_hist)

        # 插值：将源CDF映射到目标CDF对应的灰度值
        interp_values = np.interp(src_cdf, target_cdf, bin_edges)

        # 查找每个像素属于哪个bin
        bin_idx = np.searchsorted(src_bins[1:], flat, side="right")
        bin_idx_clipped = np.clip(bin_idx, 0, len(interp_values) - 1)

        # 将匹配结果还原回图像
        flat_matched = interp_values[bin_idx_clipped]
        matched_frame = img.copy()
        matched_frame[mask] = flat_matched

        # 保存这一帧的结果
        matched[i] = matched_frame

    return np.clip(matched, 0, 1)


def histogram_match_global(data, target_bin_edges, target_cdf, threshold=0):
    """
    混合精度直方图匹配,所有帧一起做：
    - 源数据：不设 bins，精确统计每个 unique 像素值的 CDF。
    - 目标数据：使用固定的 bins (如1024) 定义分布。

    参数:
    - data: (N, H, W) 源数据
    - target_bin_edges: 目标直方图边界 (M+1)
    - target_cdf: 目标 CDF (M)
    - threshold: 背景阈值
    """
    # 1. 预处理
    data = np.clip(data.astype(np.float32), 0, 1)
    matched = np.zeros_like(data)

    # 2. 提取前景像素
    mask = data > threshold
    if not np.any(mask):
        return matched

    src_pixels = data[mask]

    # --- 步骤 A: 对源数据做精确统计 (不量化) ---
    # np.unique 返回排序好的唯一值 (src_vals) 和 它们的出现次数 (counts)
    # 这一步相当于建立了源数据的 "精确直方图"
    src_vals, src_counts = np.unique(src_pixels, return_counts=True)

    # 计算源数据的精确 CDF
    src_cum_counts = np.cumsum(src_counts)
    src_cdf = src_cum_counts / src_cum_counts[-1]

    # --- 步骤 B: 准备目标数据的坐标系 ---
    # 计算目标 bin 的中心点 (Target Values)
    # 假设 bins=1024，那么 target_cdf 和 target_centers 长度都是 1024
    target_centers = (target_bin_edges[:-1] + target_bin_edges[1:]) / 2

    # 简单的容错：确保 target_cdf 和 target_centers 长度对齐
    if len(target_cdf) != len(target_centers):
        target_cdf = np.interp(target_centers, target_bin_edges, target_cdf)

    # --- 步骤 C: 建立映射表 (The Mapping Function) ---
    # 这里的逻辑是：
    # 1. 对于源图像中的每一个唯一值 (src_vals[i])
    # 2. 它的排名是 src_cdf[i]
    # 3. 去目标 CDF 里查，排名为 src_cdf[i] 的数值是多少？

    # interp 参数解释：
    # x (查询点): src_cdf (长度 = 源图像Unique值的数量)
    # xp (参考系X): target_cdf (长度 = 1024)
    # fp (参考系Y): target_centers (长度 = 1024)
    # 【注意】这里 xp 和 fp 长度一致(1024)，符合规则。x 的长度任意。
    src_vals_mapped = np.interp(src_cdf, target_cdf, target_centers)

    # 现在我们得到了一张映射表：
    # 旧值 (src_vals)  ->  新值 (src_vals_mapped)

    # --- 步骤 D: 应用映射到所有像素 ---
    # 既然我们已经有了 旧值->新值 的查找表，直接对原图做插值即可替换
    # interp 参数解释：
    # x (查询点): src_pixels (所有像素)
    # xp (参考系X): src_vals (唯一值列表)
    # fp (参考系Y): src_vals_mapped (映射后的唯一值列表)
    # 【注意】这里 xp 和 fp 长度一致 (都是Unique值的数量)，符合规则。
    matched_pixels = np.interp(src_pixels, src_vals, src_vals_mapped)

    # 4. 填回图像
    result = data.copy()
    result[mask] = matched_pixels

    return result


data_bird = np.load("data/real/if_signal_real/a2_blur2+sharpen2/sequence_000000/bird.npy")#(N,W,H)
data_front = np.load("data/real/if_signal_real/a2_blur2+sharpen2/sequence_000000/front.npy")#(N,W,H)
data_side = np.load("data/real/if_signal_real/a2_blur2+sharpen2/sequence_000000/side.npy")#(N,W,H)data_bird = np.load("data/real/if_signal_real/test/sequence/sequence_000000/bird.npy")#(N,W,H)
data_doppler = np.load("data/real/if_signal_real/a2_blur2+sharpen2/sequence_000000/doppler.npy")#(N,W,H)
#data = data[:,:,:]#(N,W,H)
bin_edges_bird, target_cdf_bird = gen(data_bird)#用模板图
bin_edges_front, target_cdf_front = gen(data_front)#用模板图
bin_edges_side, target_cdf_side = gen(data_side)#用模板图
bin_edges_doppler, target_cdf_doppler = gen(data_doppler)#用模板图
#bin_edges, target_cdf = generate_target_histogram(num_bins=51, mode="low_to_high")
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

            if file.endswith("bird.npy"):#选择要修改的numpy数据
                #  处理 npy 文件
                try:
                    data = np.load(src_path)
                    processed = histogram_match_global(data,bin_edges_bird, target_cdf_bird, threshold=0)
                    processed = np.clip(processed, 0, 1)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            elif file.endswith("front.npy"):#选择要修改的numpy数据
                #  处理 npy 文件
                try:
                    data = np.load(src_path)
                    processed = histogram_match_global(data,bin_edges_front, target_cdf_front, threshold=0)
                    processed = np.clip(processed, 0, 1)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            elif file.endswith("side.npy"):#选择要修改的numpy数据
                #  处理 npy 文件
                try:
                    data = np.load(src_path)
                    processed = histogram_match_global(data,bin_edges_side, target_cdf_side, threshold=0)
                    processed = np.clip(processed, 0, 1)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            '''
            if file.endswith("doppler.npy"):#选择要修改的numpy数据
                #  处理 npy 文件
                try:
                    data = np.load(src_path)
                    processed = histogram_match_global(data,bin_edges_doppler, target_cdf_doppler, threshold=0)
                    processed = np.clip(processed, 0, 1)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")'''



if __name__ == "__main__":
    process_all_files("data/real/if_signal_sim/heatmap_blur2+sharpen2", "data/real/if_signal_sim/b2+s2+heatmap_histogram")
