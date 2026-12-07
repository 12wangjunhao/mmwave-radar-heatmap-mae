import numpy as np
from skimage.exposure import match_histograms


def histogram_matching_batch(data, reference=None, random_template=True):
    """
    直方图匹配增强 (Histogram Matching)

    参数:
        data (ndarray): 输入数组，形状 (N,H,W)，范围 [-1,1]
        reference (ndarray): 模板图 (H,W)，范围 [-1,1]，若为 None 且 random_template=True，则从 data 中随机挑选
        random_template (bool): 是否每次随机选择模板图

    返回:
        matched_data (ndarray): 增强后的数据，形状 (N,H,W)，范围 [-1,1]
    """
    N, H, W = data.shape
    matched_data = np.zeros_like(data, dtype=np.float32)
    # 选择模板
    if reference is not None:
        ref_img = reference
    elif random_template:
        idx = np.random.randint(0, N)
        ref_img = data[idx]
    else:
        ref_img = data[0]  # 默认用第一张

    for i in range(N):
        img = data[i]

        # skimage 要求输入 [0,1] 或 [0,255]，所以先归一化到 [0,1]
        img_norm = img
        ref_norm = ref_img

        matched = match_histograms(img_norm, ref_norm)

        matched_data[i] = np.clip(matched, 0, 1.0)

    return matched_data


# 假设你的数据 shape=(3000,128,128)，范围[-1,1]
data = np.load("../MoSh/sequence_000000/bird.npy")#(N,C,W,H)
data1 = data[:,:,:]#(N,W,H)
data2 = data[12,:,:]#(W,H)
#这里的data2就是模板，可以用一个真的模板图代替（这里就是），也可以自己输入一个数组作为模板，数组每个像素点的值属于[0,1]
data_hist = histogram_matching_batch(data1, reference=data2, random_template=False)
np.save("../test_tmp/test_histogram1.npy", data_hist)
print(data_hist.shape)  # (3000,128,128)
