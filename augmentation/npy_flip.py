from random import random
import os
import numpy as np
import shutil

# ====== 处理函数 ======
def random_flip_heatmap(img: np.ndarray, horizontal=True, vertical=False, ph=1, pv=0) -> np.ndarray:
    """
    对单张或批量热力图进行随机翻转（不会修改源数据）

    参数:
    img: np.ndarray
        - 单张: (H, W) 或 (H, W, C)
        - 批量: (N, H, W) 或 (N, H, W, C)
    horizontal: 是否可能水平翻转
    vertical: 是否可能垂直翻转
    ph, pv: 翻转概率

    返回:
    新的 NumPy 数组（翻转增强后的结果）
    """
    flipped = img.copy()  # 复制一份，避免覆盖源数据

    if img.ndim == 4:  # (N,C,H,W) 批量彩色/多通道
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                single = flipped[i,j]
                if horizontal and random() < ph:
                    single = np.flip(single, axis=1)
                if vertical and random() < pv:
                    single = np.flip(single, axis=0)
                flipped[i,j] = single
        print('1')

    elif img.ndim == 3:
        #if img.shape[-1] > 1:  # (H,W,C) 单张多通道
         #   if horizontal and random() < ph:
          #      flipped = np.flip(flipped, axis=1)
           # if vertical and random() < pv:
            #    flipped = np.flip(flipped, axis=0)
        if 1:  # (N,H,W) 批量灰度
            print('2')
            for i in range(img.shape[0]):
                single = flipped[i]
                if horizontal and random() < ph:
                    single = np.flip(single, axis=1)
                if vertical and random() < pv:
                    single = np.flip(single, axis=0)
                flipped[i] = single

    elif img.ndim == 2:  # (H,W) 单张灰度
        if horizontal and random() < ph:
            flipped = np.flip(flipped, axis=1)
        if vertical and random() < pv:
            flipped = np.flip(flipped, axis=0)

    return flipped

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

            if file.endswith("bird.npy"):
                #  处理 npy 文件
                try:
                    data = np.load(src_path)
                    processed = random_flip_heatmap(data, horizontal=False, vertical=True, ph=0, pv=1)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f"⚠️ 处理失败 {src_path}: {e}")
            elif file.endswith("front.npy"):
                #  处理 npy 文件
                try:
                    data = np.load(src_path)
                    processed = random_flip_heatmap(data, horizontal=False, vertical=True, ph=0, pv=1)
                    np.save(dst_path, processed)
                    print(f" 处理完成: {src_path} → {dst_path}")
                except Exception as e:
                    print(f" 处理失败 {src_path}: {e}")
            else:
                #  其他文件原样复制
                shutil.copy2(src_path, dst_path)
                print(f" 已复制文件: {src_path} → {dst_path}")



if __name__ == "__main__":
    process_all_files("../MoSh", "../MoSh_flip")
