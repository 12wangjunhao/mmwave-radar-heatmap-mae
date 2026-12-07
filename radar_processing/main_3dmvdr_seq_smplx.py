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
from concurrent.futures import ThreadPoolExecutor, as_completed

# 导入 SMPL 模型
from smplx import SMPL

# 设置可见 GPU（例如只使用 GPU0 和 GPU4）
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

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

# ------------------------------
# 路径设置
# ------------------------------
# 雷达 IF 信号数据目录
if_location = "data/real/if_signal_sim/person_04_seq_01_frames_0000_2999_sim_if.dat"
# 标注数据 pickle 文件（包含 pose、trans、betas）
pkl_location = "data/real/20p8a/1_segs_label_dict/mmMesh.pkl"
# 输出目录（保存 MVDR 三视图及 pose 数据）
out_location = "./ouput/4_3D_heatmap/MoSh/"
# train:['KIT', 'ACCAD', 'BMLrub', 'BMLmovi', 'CNRS', 'CMU', 'DFaust', 'EKUT', 'Eyes_Japan_Dataset', 'GRAB',
# 'MoSh', 'SFU', 'SSM', 'SOMA', 'TotalCapture', 'WEIZMANN', 'PosePrior', 'TCDHands', 'Transitions']
# Missing Training subset: 'CNRS',
# test(SMPL):['HumanEva', 'MPI_HDM05']
# test(SMPLX):['HumanEva', 'HDM05']

if not os.path.isdir(out_location):
    os.makedirs(out_location)

# front_out = os.path.join(out_location, "front")
# bird_out  = os.path.join(out_location, "bird")
# side_out  = os.path.join(out_location, "side")
# pose_out  = os.path.join(out_location, "pose")
# trans_out = os.path.join(out_location, "trans")
# betas_out = os.path.join(out_location, "betas")
# doppler_out = os.path.join(out_location, "doppler")  # 新增doppler输出目录

# for folder in [front_out, bird_out, side_out, pose_out, trans_out, betas_out, doppler_out]:
#     if not os.path.isdir(folder):
#         os.makedirs(folder)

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

def visualize_three_views(front, bird, side, frame_idx=0, save_path=None):
    """修改后的三视图可视化函数"""
    fig = plt.figure(figsize=(15, 5))

    # Front view (128x50)
    ax1 = plt.subplot(131)
    im1 = ax1.imshow(front.T, cmap='jet', aspect='auto')
    ax1.set_title(f'Front view, frame {frame_idx}')
    ax1.set_xlabel('Range')
    ax1.set_ylabel('Height')

    # Bird view (128x128)
    ax2 = plt.subplot(132)
    im2 = ax2.imshow(bird, cmap='jet')  # 不设置aspect，保持方形
    ax2.set_title(f'Bird view, frame {frame_idx}')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')

    # Side view (128x50)
    ax3 = plt.subplot(133)
    im3 = ax3.imshow(side.T, cmap='jet', aspect='auto')
    ax3.set_title(f'Side view, frame {frame_idx}')
    ax3.set_xlabel('Range')
    ax3.set_ylabel('Height')

    # 添加颜色条
    plt.colorbar(im1, ax=ax1)
    plt.colorbar(im2, ax=ax2)
    plt.colorbar(im3, ax=ax3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

def visualize_mesh_from_pose(pose, smpl_model, save_path=None):
    try:
        pose_tensor = torch.tensor(pose, dtype=torch.float32).unsqueeze(0)
        mesh_output = smpl_model.forward(pose=pose_tensor)
        vertices = mesh_output.vertices.squeeze(0).detach().cpu().numpy()  # (N, 3)
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], c='lightblue', s=1)
        ax.set_title("SMPL Mesh")
        if save_path:
            plt.savefig(save_path, dpi=150)
            plt.close(fig)
        else:
            plt.show()
    except Exception as e:
        print("Error in SMPL mesh visualization:", e)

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
        frames_range = clutter_removal_gpu(frames_range, axis=-2)#length, 3, 4, 128, 256)
        # frames_range = MTI_filter(frames_range)


    channel_doppler = fft_with_window_gpu(frames_range[..., range_bin_begin:range_bin_end], axis=-2, shift_flag=True, gpu_device=gpu_device)
    channel_doppler = torch.abs(torch.mean(channel_doppler, axis=(1, 2)))  # (batch_length, 128, 128)

    channel_angle=frames_range.reshape(length_size, tx_size*rx_size, chirp_loops, adc_samples) #(batch_length, 12, 128, 256)
    channel_angle, front_hm, bird_hm, side_hm=cal_X_Y_plane_MVDR1D_energy_MP_batch_gpu(channel_angle, steer_mat, r_idx_mat) #(batch_length, 128, 128)

    return channel_doppler, channel_angle, front_hm, bird_hm, side_hm

def get_next_chunk_index(folder, prefix, ext):
    files = glob.glob(os.path.join(folder, f"{prefix}_chunk_*{ext}"))
    indices = []
    for f in files:
        base = os.path.basename(f)
        try:
            num = int(base.replace(f"{prefix}_chunk_", "").split(ext)[0])
            indices.append(num)
        except:
            continue
    return 0 if len(indices) == 0 else max(indices) + 1

# ------------------------------
# SMPL 关节提取函数
# ------------------------------
def extract_joints_from_smpl_params(smpl_params, model, device):
    """从SMPL参数中提取关节位置（优化版 - 批处理）"""
    with torch.no_grad():
        # 将NumPy数组转换为PyTorch张量并直接处理整个序列
        smpl_params_torch = {
            'global_orient': torch.tensor(smpl_params['global_orient'], dtype=torch.float32).to(device),
            'body_pose': torch.tensor(smpl_params['body_pose'], dtype=torch.float32).to(device),
            'trans': torch.tensor(smpl_params['trans'], dtype=torch.float32).to(device),
            'betas': torch.tensor(smpl_params['betas'], dtype=torch.float32).to(device),
        }

        # 获取批次大小
        bs = smpl_params_torch['global_orient'].shape[0]

        # 设置其他未使用的参数为零张量
        smpl_params_torch['jaw_pose'] = torch.zeros(bs, 3).to(device)
        smpl_params_torch['leye_pose'] = torch.zeros(bs, 3).to(device)
        smpl_params_torch['reye_pose'] = torch.zeros(bs, 3).to(device)
        smpl_params_torch['left_hand_pose'] = torch.zeros(bs, 45).to(device)
        smpl_params_torch['right_hand_pose'] = torch.zeros(bs, 45).to(device)
        smpl_params_torch['expression'] = torch.zeros(bs, 10).to(device)

        # 一次前向传播处理整个序列
        smpl_output = model(**smpl_params_torch)
        joints = smpl_output.joints[:, 0:25]  # 获取前25个关节

        return joints.cpu().numpy()

# ------------------------------
# 保存序列数据的函数（替代原有的chunk保存函数）
# ------------------------------
def save_sequence_data(sequence_data, sequence_idx, dataset_name):
    """保存完整序列数据到单个文件，按数据集分层存储"""
    if not os.path.exists(out_location):
        os.makedirs(out_location)

    # 创建数据集子目录
    sub_root = os.path.join(out_location, dataset_name)
    if not os.path.exists(sub_root):
        os.makedirs(sub_root)

    # 使用6位数序列编号 (可容纳100万条序列)
    sequence_path = os.path.join(sub_root, f'sequence_{sequence_idx:06d}')
    if not os.path.exists(sequence_path):
        os.makedirs(sequence_path)

    # 热图数据保存为.npy文件（支持内存映射）
    np.save(os.path.join(sequence_path, 'front.npy'), np.stack(sequence_data['front']))
    np.save(os.path.join(sequence_path, 'bird.npy'), np.stack(sequence_data['bird']))
    np.save(os.path.join(sequence_path, 'side.npy'), np.stack(sequence_data['side']))
    np.save(os.path.join(sequence_path, 'doppler.npy'), np.stack(sequence_data['doppler']))

    # 其他元数据保存为.pt文件，增加joints和smpl_params字段
    metadata_dict = {
        'pose': sequence_data['pose'],
        'trans': sequence_data['trans'],
        'betas': sequence_data['betas'],
        'action_name': sequence_data['action_name'],
        'frame_count': sequence_data['frame_count']
    }

    # 如果有关节数据，也添加到元数据中
    # if 'joints' in sequence_data and sequence_data['joints'] is not None:
    metadata_dict['joints'] = sequence_data['joints']

    # 如果有完整SMPL参数，也添加到元数据中
    # if 'smpl_params' in sequence_data and sequence_data['smpl_params'] is not None:
    metadata_dict['smpl_params'] = sequence_data['smpl_params']

    # 使用torch.save保存元数据
    torch.save(metadata_dict, os.path.join(sequence_path, 'metadata.pt'))
    print(f"Saved sequence {sequence_idx} with {sequence_data['frame_count']} frames: {sequence_data['action_name']}")
    return sequence_idx + 1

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
    if action_name not in label_dict["pose_dict"]:
        print(f"Warning: LABEL of {action_name} not found!")
        return None  # 返回None表示这个文件没有产生有效数据

    pose_all = label_dict["pose_dict"][action_name]
    trans_all = label_dict["trans_dict"][action_name]
    betas = label_dict["betas_dict"][action_name]
    if pose_all.shape[0] != frame_size + 1:
        print(f"Warning: Frame count mismatch for {action_name}. Pose: {pose_all.shape[0]}, radar: {frame_size}")
        return None

    # 创建SMPL参数字典用于关节提取
    smpl_params = {
        'global_orient': pose_all[:, :3],  # 全局旋转
        'body_pose': pose_all[:, 3:72],      # 身体姿态
        'trans': trans_all,               # 平移
        'betas': betas                      # 体型参数
    }

    # 使用SMPL模型提取关节位置
    # joints = None
    # smpl_params_long = None
    # 只有第一次创建模型
    if not hasattr(process, 'smpl_model') or process.smpl_model is None:
        process.smpl_model = SMPL(model_path="./lib/smpl/SMPL_NEUTRAL.pkl", gender='neutral').to(gpu_device)

    # 从SMPL参数中提取关节位置
    joints = extract_joints_from_smpl_params(smpl_params, process.smpl_model, gpu_device)

    # 创建与RoHM格式相同的SMPL参数长向量
    smpl_params_long = np.concatenate(
        [pose_all, trans_all, betas.reshape(betas.shape[0], -1)],
        axis=1
    )

    # 处理结果存储 - 改为序列形式，包含关节数据
    sequence_data = {
        'front': [],
        'bird': [],
        'side': [],
        'doppler': [],
        'pose': pose_all,  # 存储完整序列的姿态
        'trans': trans_all,  # 存储完整序列的平移
        'betas': betas,
        'action_name': action_name,
        'frame_count': frame_size,
        'joints': joints,  # 存储关节位置数据
        'smpl_params': smpl_params_long  # 存储完整SMPL参数
    }

    piece_size = frame_size // piece_length
    pbar = tqdm(range(piece_size), desc=f'Processing {action_name}', dynamic_ncols=True, leave=False, position=1)
    for piece_no in pbar:
        begin = piece_no * piece_length
        end = (piece_no + 1) * piece_length
        data_piece = data_ori[begin:end]

        doppler_hm, _, front_hm, bird_hm, side_hm = get_MVDR(data_piece, steer_mat.to(gpu_device), r_idx_mat, gpu_device)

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
# 主函数：分配文件到各线程处理
# ------------------------------
if __name__ == '__main__':
    with open(pkl_location, 'rb') as f:
        label_dict = pickle.load(f)
    print("Loaded label_dict with keys:", list(label_dict.keys()))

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
        part = os.path.basename(path).replace(".npy", "")
        gpu_id = file_idx % gpu_count
        data_items.append([path, out_location, part, gpu_id])

    print("Total tasks:", len(data_items))
    print(f"Available GPUs: {gpu_count}")

    # 序列索引计数器 - 从已有序列数量开始计数，避免覆盖
    existing_sequences = glob.glob(os.path.join(out_location, 'sequence_*'))
    sequence_idx = len(existing_sequences)
    print(f"Starting from sequence index: {sequence_idx} (found {sequence_idx} existing sequences)")

    # 尝试初始化一个全局SMPL模型
    gpu_device = torch.device(f"cuda:{1}")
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

    print("All sequences processed and saved!")
