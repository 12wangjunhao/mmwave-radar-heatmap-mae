import numpy as np
import torch
import os
import time
import glob
import sys
import threading
import multiprocessing as mp
import pickle
import matplotlib.pyplot as plt
from tqdm import tqdm
# 导入 SMPL 模型
from smplx import SMPL

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# ------------------------------
# 全局参数
# ------------------------------
range_bin_begin = 1  # 不能为 0
antenna_size = 12
# range-angle 参数
range_bin_size = 128
range_bin_end = range_bin_begin + range_bin_size
# MVDR 参数
x_bin_size = 128
y_bin_size = 128
z_bin_size = 50
y_bin_begin = range_bin_begin
bin_len = 4.0
# 每次处理的帧数（分片处理）
piece_length = 1
# 每个 chunk 保存的帧数
chunk_size = 1000
# 噪声比率
noise_rate = 0.05

#检查gpu是否可用
print(f"CUDA是否可用: {torch.cuda.is_available()}")
print(f"GPU数量: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("没有可用的GPU")

# ------------------------------
# 路径设置
# ------------------------------
# 雷达 IF 信号数据目录
#if_location = "./if_signal_sim/"
if_location = "data/real/if_signal_sim/test"
# 输出目录（保存 MVDR 三视图及 pose 数据）
out_location = "data/real/if_signal_sim/test/heatmap_sim2"
# train:['KIT', 'ACCAD', 'BMLrub', 'BMLmovi', 'CNRS', 'CMU', 'DFaust', 'EKUT', 'Eyes_Japan_Dataset', 'GRAB',
# 'MoSh', 'SFU', 'SSM', 'SOMA', 'TotalCapture', 'WEIZMANN', 'PosePrior', 'TCDHands', 'Transitions']
# Missing Training subset: 'CNRS',
# test(SMPL):['HumanEva', 'MPI_HDM05']
# test(SMPLX):['HumanEva', 'HDM05']




# ------------------------------
# FFT 与 MVDR 相关函数
# ------------------------------
def fft_with_window_gpu(mat, axis=-1, shift_flag=False, gpu_device=None):
    mat_shape = mat.shape
    dim = np.ones_like(mat_shape, dtype=int)
    dim[axis] = mat_shape[axis]
    wd = torch.hamming_window(mat_shape[axis], periodic=False, alpha=0.54, beta=0.46, dtype=torch.float32).reshape(tuple(dim)).to(gpu_device)
    result = torch.fft.fft(mat * wd, dim=axis)
    if shift_flag:
        result = torch.fft.fftshift(result, dim=axis)
    return result

def clutter_removal_gpu(mat, axis=-2):
    return mat - mat.mean(dim=axis, keepdims=True)

## data=b*12*128*256
def cal_X_Y_plane_MVDR1D_energy_MP_batch_gpu(rfft, steer_mat, r_idx_mat): #(batch, 12, 128, 256), (128, 128, 50, 12), (128, 128, 50)
    rfft=rfft[:,:,:,r_idx_mat].permute((0,3,4,5,1,2))#(batch, 128, 128, 50, 12, 128)
    x_mat = rfft  # (batch, 128, 128, 50, 12, 128)
    xH_mat=torch.conj(rfft.permute(0,1,2, 3,5,4)) #(batch, 128, 128, 50, 128, 12)
    R_mat=torch.matmul(x_mat, xH_mat) #(batch,128,128,50, 12,12)
    R_mat=R_mat.cfloat()
    R_1_mat=torch.linalg.pinv(R_mat, hermitian=True) #(batch,128,128,50,12,12)
    R_1_mat=R_1_mat.cfloat()
    a_mat=steer_mat[None,:,:,:,:,None] #(1,128,128,50,12,1)
    aH_mat=torch.conj(steer_mat)[None,:,:,:,None,:] #(1,128,128,50,1,12)
    p_mat=1/torch.matmul(torch.matmul(aH_mat, R_1_mat), a_mat)
    data=torch.abs(p_mat.squeeze(-1).squeeze(-1))#(batch, 128, 128, 50)
    front_hm=data.mean(2)#(batch, 128, 50)
    bird_hm=data.mean(3)#(batch, 128, 128)
    side_hm=data.mean(1)#(batch, 128, 50)
    return data, front_hm, bird_hm, side_hm #(batch, 128, 128, 50)


def get_MVDR(data, steer_mat, r_idx_mat, gpu_device):
    length_size, tx_size, rx_size, chirp_loops, adc_samples = data.shape
    data = torch.from_numpy(np.asarray(data))
    data = data.view(length_size, tx_size, rx_size, chirp_loops, adc_samples)
    with torch.no_grad():
        data = data.cfloat().to(gpu_device)

        signal_mean = torch.mean(torch.abs(data))
        data += (torch.normal(0, signal_mean * noise_rate, size=data.shape)
                 + 1j * torch.normal(0, signal_mean * noise_rate, size=data.shape)).to(gpu_device)

        frames_tensor = data
        frames_range = fft_with_window_gpu(frames_tensor, axis=-1, shift_flag=False, gpu_device=gpu_device)
        ##for each range, calculate stft and then sum
        #frames_range = clutter_removal_gpu(frames_range, axis=-2)#length, 3, 4, 128, 256)###去掉，sim不做
        #frames_range = clutter_removal_gpu(frames_range, axis=-2)  # length, 3, 4, 128, 256)###去掉，sim不做
        # frames_range = MTI_filter(frames_range)


    channel_doppler = fft_with_window_gpu(frames_range[..., range_bin_begin:range_bin_end], axis=-2, shift_flag=True, gpu_device=gpu_device)
    channel_doppler = torch.abs(torch.mean(channel_doppler, axis=(1, 2)))  # (batch_length, 128, 128)

    channel_angle=frames_range.reshape(length_size, tx_size*rx_size, chirp_loops, adc_samples) #(batch_length, 12, 128, 256)
    channel_angle, front_hm, bird_hm, side_hm=cal_X_Y_plane_MVDR1D_energy_MP_batch_gpu(channel_angle, steer_mat, r_idx_mat) #(batch_length, 128, 128)

    return channel_doppler, channel_angle, front_hm, bird_hm, side_hm

#------------------------------------------------------------------

def cal_steering_matrix(antenna_size, x_bin_size, y_bin_size, z_bin_size, y_bin_begin, bin_len):
    x_vec = (np.arange(x_bin_size - 1, -1, -1, dtype=np.float64)[:, np.newaxis, np.newaxis] - (x_bin_size) // 2) * bin_len
    y_vec = np.arange(y_bin_begin, y_bin_size + y_bin_begin, dtype=np.float64)[np.newaxis, :, np.newaxis]* bin_len
    z_vec = (np.arange(z_bin_size - 1, -1, -1, dtype=np.float64)[np.newaxis, np.newaxis, :] - (z_bin_size) // 2) * bin_len

    r_mat = np.sqrt(np.square(x_vec) + np.square(y_vec) + np.square(z_vec))
    r_idx_mat = (r_mat / 4.3).astype(np.int64)  # (x_bin_size, y_bin_size, z_bin_size)

    xy_mat=np.sqrt(np.square(x_vec) + np.square(y_vec) + np.zeros_like(z_vec))
    yz_mat=np.sqrt(np.square(y_vec) + np.square(z_vec) + np.zeros_like(x_vec))

    sin_h_mat = x_vec / xy_mat
    sin_v_mat = z_vec / yz_mat

    antenna_xloc=[0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7]
    antenna_yloc=[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]

    steer_mat = []
    for i in range(antenna_size):
        steer_mat.append(np.exp(-1j * np.pi * (antenna_xloc[i] * sin_h_mat+ antenna_yloc[i] * sin_v_mat)))

    steer_mat = np.stack(steer_mat, axis=0)  # (antenna_size,x_bin_size,y_bin_size, z_bin_size)
    steer_mat = steer_mat.transpose((1, 2, 3, 0))
    return torch.from_numpy(steer_mat).cfloat(), torch.from_numpy(r_idx_mat).long()


# ------------------------------
# 三视图可视化函数
# ------------------------------
def process_mvdr_output(heatmap):
    """处理MVDR输出：取log并归一化"""
    # 添加小值避免log(0)
    eps = 1e-10
    heatmap = np.log(heatmap + eps)

    # 归一化到[0,1]
    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))
    return heatmap


# ------------------------------
# 全局进度条及锁（用于所有文件处理）
# ------------------------------
global_lock = threading.Lock()
global_progress = tqdm(total=0, desc="Total Files", dynamic_ncols=True, position=0)


# ------------------------------
# 采用 ThreadPoolExecutor 的包装函数
# ------------------------------
def init_process(gpu_id):
    """初始化进程的GPU设置"""
    torch.cuda.set_device(gpu_id)
    print(f"Process initialized with GPU {gpu_id}")


def process_wrapper(data_item):
    process(data_item)
    with global_lock:
        global_progress.update(1)
        print(f"Updated progress: now {global_progress.n}/{global_progress.total}")
        torch.cuda.empty_cache()


def process(data_item):
    """修改处理函数以保存完整序列数据，包括SMPL关节数据"""
    path, outfolder, part, gpu_id = data_item
    gpu_device = torch.device(f"cuda:{gpu_id}")
    data_ori = np.load(path)
    frame_size = len(data_ori)

    base_name = os.path.basename(path)
    action_name = "__".join(base_name.split("__")[:4])
    print("Extracted action_name:", action_name)




    # 使用SMPL模型提取关节位置
    # joints = None
    # smpl_params_long = None
    # 只有第一次创建模型
    if not hasattr(process, 'smpl_model') or process.smpl_model is None:
        process.smpl_model = SMPL(model_path="./lib/smpl/SMPL_NEUTRAL.pkl", gender='neutral').to(gpu_device)


    # 处理结果存储 - 改为序列形式，包含关节数据
    sequence_data = {
        'front': [],
        'bird': [],
        'side': [],
        'doppler': [],
        'action_name': action_name,
        'frame_count': frame_size,
    }

    piece_size = frame_size // piece_length
    pbar = tqdm(range(piece_size), desc=f'Processing {action_name}', dynamic_ncols=True, leave=False, position=1)
    for piece_no in pbar:
        begin = piece_no * piece_length
        end = (piece_no + 1) * piece_length
        data_piece = data_ori[begin:end]

        doppler_hm, _, front_hm, bird_hm, side_hm = get_MVDR(data_piece, steer_mat.to(gpu_device), r_idx_mat,
                                                             gpu_device)

        # 转换为numpy并进行后处理
        front_np = process_mvdr_output(front_hm.cpu().numpy())
        bird_np = process_mvdr_output(bird_hm.cpu().numpy())
        side_np = process_mvdr_output(side_hm.cpu().numpy())
        doppler_np = process_mvdr_output(doppler_hm.cpu().numpy())

        # 添加到序列数据中
        sequence_data['front'].extend(front_np)
        sequence_data['bird'].extend(bird_np)
        sequence_data['side'].extend(side_np)
        sequence_data['doppler'].extend(doppler_np)
    # ------------------------------
    # 可视化3D MVDR
    # ------------------------------
    sequence_data['front'] = np.array(sequence_data['front'])
    sequence_data['bird'] = np.array(sequence_data['bird'])
    sequence_data['side'] = np.array(sequence_data['side'])
    sequence_data['doppler'] = np.array(sequence_data['doppler'])
    # 确保所有数据长度一致
    # save_dir = os.path.join(outfolder, "viz_three_views", action_name)
    # os.makedirs(save_dir, exist_ok=True)
    # num_frames = sequence_data['front'].shape[0]
    # for frame_idx in range(num_frames):
    #     save_path = os.path.join(save_dir, f"{action_name}__frame{frame_idx:04d}.png")
    #     visualize_three_views(sequence_data['front'][frame_idx],
    #                         sequence_data['bird'][frame_idx],
    #                         sequence_data['side'][frame_idx],
    #                         frame_idx=frame_idx, save_path=save_path)
    return sequence_data


# ------------------------------
# 保存序列数据的函数（替代原有的chunk保存函数）
# ------------------------------
sequence_records = []   # // ADD
def save_sequence_data(sequence_data, sequence_idx, dataset_name):
    """修改版本 - 直接在out_location下创建sequence文件夹"""

    required_keys = ['front', 'bird', 'side', 'doppler']
    missing_keys = [key for key in required_keys if key not in sequence_data]

    if missing_keys:
        print(f"错误: 缺少热图数据: {missing_keys}")
        return sequence_idx

    if not os.path.exists(out_location):
        os.makedirs(out_location)

    # 直接在out_location下创建sequence文件夹
    sequence_root = os.path.join(out_location, "sequence")
    if not os.path.exists(sequence_root):
        os.makedirs(sequence_root)

    sequence_path = os.path.join(sequence_root, f'sequence_{sequence_idx:06d}')
    if not os.path.exists(sequence_path):
        os.makedirs(sequence_path)

    try:
        # 保存4个热图文件
        np.save(os.path.join(sequence_path, 'front.npy'), np.stack(sequence_data['front']))
        np.save(os.path.join(sequence_path, 'bird.npy'), np.stack(sequence_data['bird']))
        np.save(os.path.join(sequence_path, 'side.npy'), np.stack(sequence_data['side']))
        np.save(os.path.join(sequence_path, 'doppler.npy'), np.stack(sequence_data['doppler']))

        # // ADD ↓↓↓ 记录映射关系
        sequence_records.append([f"sequence_{sequence_idx:06d}", sequence_data['action_name']])

        print(f"保存热图序列 {sequence_idx}")
        return sequence_idx + 1

    except Exception as e:
        print(f"保存序列 {sequence_idx} 时出错: {e}")
        return sequence_idx


# ------------------------------
# 主函数：分配文件到各线程处理
# ------------------------------
if __name__ == '__main__':

    steer_mat, r_idx_mat = cal_steering_matrix(antenna_size, x_bin_size, y_bin_size, z_bin_size, y_bin_begin, bin_len)

    # 创建输出目录
    os.makedirs(out_location, exist_ok=True)

    radar_files = glob.glob(os.path.join(if_location, "*.npy"))
    radar_files.sort()
    print("Total files found:", len(radar_files))

    global_progress.total = len(radar_files)
    global_progress.refresh()

    # 修改数据项分配方式
    gpu_count = torch.cuda.device_count()
    data_items = []
    for file_idx, path in enumerate(radar_files):
        part = os.path.basename(path).replace(".dat", "")
        gpu_id = file_idx % gpu_count
        data_items.append([path, out_location, part, gpu_id])

    print("Total tasks:", len(data_items))
    print(f"Available GPUs: {gpu_count}")

    # 序列索引计数器 - 从已有序列数量开始计数，避免覆盖
    existing_sequences = glob.glob(os.path.join(out_location, 'sequence_*'))
    sequence_idx = len(existing_sequences)
    print(f"Starting from sequence index: {sequence_idx} (found {sequence_idx} existing sequences)")

    # 尝试初始化一个全局SMPL模型
    gpu_device = torch.device(f"cuda:{0}")
    print("Initializing global SMPL model...")
    global_smpl_model = SMPL(model_path="./lib/smpl/SMPL_NEUTRAL.pkl", gender='neutral').to(gpu_device)
    print("SMPL model initialized successfully.")

    # 处理每个文件，每个文件生成一个序列
    for data_item in tqdm(data_items, desc="Processing files", dynamic_ncols=True):
        sequence_data = process(data_item)
        if sequence_data is not None:
            # 从文件路径中提取数据集名称
            input_path = data_item[0]  # 输入文件路径
            # 提取路径中的数据集名称（如ACCAD, BMLrub等）
            dataset_name = os.path.basename(os.path.dirname(input_path))
            # 保存为单个序列文件，按数据集分层存储
            sequence_idx = save_sequence_data(sequence_data, sequence_idx, dataset_name)

        torch.cuda.empty_cache()

    import csv

    csv_path = os.path.join(out_location, "sequence_map.csv")  # // ADD
    with open(csv_path, 'w', newline='') as f:  # // ADD
        writer = csv.writer(f)  # // ADD
        writer.writerow(["sequence_folder", "action_name"])  # // ADD
        writer.writerows(sequence_records)  # // ADD
    print(f"✅ 已保存序列映射表: {csv_path}")  # // ADD

    print("All sequences processed and saved!")
