import numpy as np
import cv2

def crop_heatmap_batch(imgs: np.ndarray, threshold: float = 0.0, kernel_size: int = 5, padding: int = 10,
                       use_morphology: bool = True, return_coords: bool = False):
    """
    批量裁剪热力图中的非黑色信息区域 (适配 numpy 格式数据)

    参数:
    imgs (np.ndarray): 输入数据，形状 [N,H,W]，像素范围 [-1,1]
    threshold (float): 阈值，大于此值的像素被视为有效信息
    kernel_size (int): 形态学操作的核大小
    padding (int): 裁剪框边距
    use_morphology (bool): 是否使用形态学操作去除噪声
    return_coords (bool): 是否返回裁剪坐标

    返回:
    如果 return_coords=True: 返回 (裁剪后的批量图像, 裁剪坐标列表)
    否则: 返回裁剪后的批量图像
    """

    imgs = imgs.astype(np.float32)
    N, H, W = imgs.shape
    cropped_imgs = []
    coords_list = []

    for i in range(N):
        img = imgs[i]

        # 1. 归一化到 [0,255]，便于 OpenCV 处理
        img_255 = ((img + 1) / 2 * 255).astype(np.uint8)

        # 2. 创建二值掩膜
        _, binary_mask = cv2.threshold(img_255, int((threshold + 1) / 2 * 255), 255, cv2.THRESH_BINARY)

        # 3. 可选：形态学操作去除噪声
        if use_morphology:
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

        # 4. 查找轮廓
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            # 如果没检测到有效区域，保留原图
            cropped_imgs.append(img)
            coords_list.append((0, 0, W, H))
            continue

        # 5. 合并所有轮廓，计算外接矩形
        all_points = np.concatenate(contours)
        x, y, w, h = cv2.boundingRect(all_points)

        # 添加边距
        x = max(0, x - padding)
        y = max(0, y - padding)
        new_width = min(W - x, w + 2 * padding)
        new_height = min(H - y, h + 2 * padding)

        # 6. 执行裁剪
        cropped = img[y:y + new_height, x:x + new_width]

        cropped_imgs.append(cropped)
        coords_list.append((x, y, new_width, new_height))

    cropped_imgs = np.array(cropped_imgs, dtype=np.float32)

    if return_coords:
        return cropped_imgs, coords_list
    return cropped_imgs


# 假设你的数据 shape=(3000,128,128)，范围[-1,1]
data = np.load("../heatmaps-mmMesh_/Xue_activity_0__000degree.npy")#(N,C,W,H)
data = data[:,0,:,:]#(N,W,H)
data_cropping = crop_heatmap_batch(data, threshold=-0.96, kernel_size=5, padding=5, use_morphology=False, return_coords=False)
np.save("../heatmaps_npy_aug_cropping/Xue_activity_0__000degree.npy", data_cropping)
print(data_cropping.shape)  # (3000,128,128)
