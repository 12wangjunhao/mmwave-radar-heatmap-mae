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
import argparse
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.spatial.transform import Rotation
import smplx

os.environ["CUDA_VISIBLE_DEVICES"] = "4"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ------------------------------
# Global Parameters
# ------------------------------
range_bin_begin = 1  # 不能为 0
antenna_size = 12

# range-angle Parameters
range_bin_size = 128
range_bin_end = range_bin_begin + range_bin_size

# MVDR Parameters
x_bin_size = 128
y_bin_size = 128
z_bin_size = 50
y_bin_begin = range_bin_begin
bin_len = 4.0

# Number of frames to process per chunk
piece_length = 1

# Number of frames to save per chunk
chunk_size = 1000

# Noise ratio
noise_rate = 0.0

# ------------------------------
# Path Settings
# ------------------------------
# These default paths will be overridden by command line arguments
DEFAULT_IF_LOCATION = "data/real/if_signal_real"
DEFAULT_MESH_LOCATION = "data/real/20p8a/1_segs_v/mmMesh/mmMesh__Subject_04__Action_01__196degree.npy"
DEFAULT_OUT_LOCATION = "work/compare/ouput/4_3D_heatmap_realif"
DEFAULT_DATASET_NAME = "mmGPE_real"

# Use default paths first, then update in main function based on command line arguments
if_location = DEFAULT_IF_LOCATION
mesh_location = DEFAULT_MESH_LOCATION
out_location = DEFAULT_OUT_LOCATION
dataset_name = DEFAULT_DATASET_NAME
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
# Three-view visualization function
# ------------------------------
def process_mvdr_output(heatmap):
    """Process MVDR output: take log and normalize"""
    # Add small value to avoid log(0)
    eps = 1e-10
    heatmap = np.log(heatmap + eps)

    # Normalize to [0,1]
    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))
    return heatmap

def visualize_three_views(front, bird, side, frame_idx=0, save_path=None):
    """Modified three-view visualization function"""
    fig = plt.figure(figsize=(15, 5))

    # Front view (128x50)
    ax1 = plt.subplot(131)
    im1 = ax1.imshow(front.T, cmap='jet', aspect='auto')
    ax1.set_title(f'Front view, frame {frame_idx}')
    ax1.set_xlabel('Range')
    ax1.set_ylabel('Height')

    # Bird view (128x128)
    ax2 = plt.subplot(132)
    im2 = ax2.imshow(bird, cmap='jet')  # No aspect setting, keep square
    ax2.set_title(f'Bird view, frame {frame_idx}')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')

    # Side view (128x50)
    ax3 = plt.subplot(133)
    im3 = ax3.imshow(side.T, cmap='jet', aspect='auto')
    ax3.set_title(f'Side view, frame {frame_idx}')
    ax3.set_xlabel('Range')
    ax3.set_ylabel('Height')

    # Add color bar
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
# FFT and MVDR related functions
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

    antenna_xloc=[0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5]
    antenna_yloc=[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]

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

        # signal_mean = torch.mean(torch.abs(data))
        # data += (torch.normal(0, signal_mean * noise_rate, size=data.shape)
        #          + 1j * torch.normal(0, signal_mean * noise_rate, size=data.shape)).to(gpu_device)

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
# SMPLX joint extraction function
# ------------------------------
def extract_joints_from_smplx_params(smplx_params, model, device):
    """Extract SMPLX joint positions (optimized version - batch processing)"""
    with torch.no_grad():
        # Print all input shapes for debugging
        print(f"SMPLX input shapes:")
        for key, value in smplx_params.items():
            print(f"  {key}: {value.shape}")

        # Simple check: if betas only has 1 dimension or only 1 sample, automatically repeat to match pose size
        betas = smplx_params['betas']
        if len(betas.shape) == 1 or betas.shape[0] == 1:  # Shape is (10,) or (1,10)
            bs = smplx_params['global_orient'].shape[0]  # Use batch size of global_orient
            print(f"Expanding betas from shape {betas.shape} to ({bs}, {betas.shape[-1]})")
            if len(betas.shape) == 1:
                betas = np.tile(betas[None, :], (bs, 1))  # Expand to bs frames
            else:
                betas = np.tile(betas, (bs, 1))
            smplx_params['betas'] = betas  # Replace original value
            print(f"  Updated betas shape: {betas.shape}")

        smplx_params_torch = {
            'transl': torch.tensor(smplx_params['transl'], dtype=torch.float32).to(device),
            'betas': torch.tensor(smplx_params['betas'], dtype=torch.float32).to(device),
            'global_orient': torch.tensor(smplx_params['global_orient'], dtype=torch.float32).to(device),
            'body_pose': torch.tensor(smplx_params['body_pose'], dtype=torch.float32).to(device),
        }

        bs = smplx_params_torch['global_orient'].shape[0]

        smplx_params_torch['jaw_pose'] = torch.zeros(bs, 3).to(device)
        smplx_params_torch['leye_pose'] = torch.zeros(bs, 3).to(device)
        smplx_params_torch['reye_pose'] = torch.zeros(bs, 3).to(device)
        smplx_params_torch['left_hand_pose'] = torch.zeros(bs, 45).to(device)
        smplx_params_torch['right_hand_pose'] = torch.zeros(bs, 45).to(device)
        smplx_params_torch['expression'] = torch.zeros(bs, 10).to(device)

        # 一次前向传播处理整个序列
        smplx_output = model(**smplx_params_torch)
        joints = smplx_output.joints[:, 0:25]  # 获取前25个关节

        return joints.cpu().numpy()

# ------------------------------
# Save sequence data function
# ------------------------------
def save_sequence_data(sequence_data, sequence_idx, dataset_name):
    """Save complete sequence data to a single file, store by dataset"""
    if not os.path.exists(out_location):
        os.makedirs(out_location)

    # 创建数据集子目录，使用参数中的数据集名称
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

    # 其他元数据保存为.pt文件，增加joints和smplx_params字段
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

    # 如果有完整SMPLX参数，也添加到元数据中
    # if 'smplx_params' in sequence_data and sequence_data['smplx_params'] is not None:
    metadata_dict['smplx_params'] = sequence_data['smplx_params']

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
    """修改处理函数以保存完整序列数据，适用于真实数据"""
    path, outfolder, part, gpu_id = data_item
    gpu_device = torch.device(f"cuda:{gpu_id}")
    data_ori = np.load(path)
    frame_size = len(data_ori)

    base_name = os.path.basename(path)
    seq_id = base_name.split('.')[0]  # 例如 's101'
    print("Processing sequence ID:", seq_id)

    # 加载对应的姿态数据文件
    pmat_file = os.path.join(mesh_location, f"{seq_id}-pmat.dat")
    trans_file = os.path.join(mesh_location, f"{seq_id}-trans.dat")
    betas_file = os.path.join(mesh_location, f"{seq_id}-betas.dat")

    # 检查文件是否存在
    if not (os.path.exists(pmat_file) and os.path.exists(trans_file) and os.path.exists(betas_file)):
        print(f"Warning: Missing pose data files for {seq_id}")
        return None

    # 加载姿态参数 - 按照vis.py的方式，直接使用np.load
    pose_all = load_dat_file(pmat_file)  # 应该是(F,24,3,3)格式
    trans_all = load_dat_file(trans_file)  # 应该是(F,3)格式
    betas = load_dat_file(betas_file)     # 可能是(10,)或(F,10)格式

    # 检查数据是否加载成功
    if pose_all is None or trans_all is None or betas is None:
        print(f"Warning: Failed to load pose data for {seq_id}")
        return None

    try:
        # 直接处理已知格式的数据: pose_all (1500, 24, 3, 3), trans (1500, 1, 3), betas (1500, 10)

        # 1. 将旋转矩阵转换为轴角表示
        frame_count = pose_all.shape[0]
        global_orient = np.zeros((frame_count, 3))  # 全局旋转的轴角表示
        body_pose = np.zeros((frame_count, 21*3))   # 身体姿态的轴角表示

        print(f"Converting rotation matrices to axis-angle representation...")
        # 全局旋转 - 第一个关节
        for i in range(frame_count):
            # 使用scipy的Rotation转换旋转矩阵为轴角
            r = Rotation.from_matrix(pose_all[i, 0])
            global_orient[i] = r.as_rotvec()  # 转换为轴角

            # 身体姿态 - 其余关节（区间[1,22)）
            for j in range(1, 22):  # 取前21个身体关节（排除全局旋转）
                r = Rotation.from_matrix(pose_all[i, j])
                body_pose[i, (j-1)*3:(j-1)*3+3] = r.as_rotvec()  # 转换为轴角

        print(f"Global orient shape (axis-angle): {global_orient.shape}")
        print(f"Body pose shape (axis-angle): {body_pose.shape}")

        # 保存轴角表示的原始姿态数据以便后续连接
        pose_axis_angle = np.concatenate([global_orient, body_pose], axis=1)  # (F, 3+63=66)

        # 2. 将trans从(F,1,3)转换为(F,3)
        trans_all = trans_all.reshape(trans_all.shape[0], 3)

        # 3. 将betas展开为与姿态相同的帧数
        if len(betas.shape) == 1:  # 形状是(10,)
            print(f"Expanding betas from shape {betas.shape} to ({frame_count}, {betas.shape[0]})")
            betas = np.tile(betas[None, :], (frame_count, 1))  # 展开到所有帧

        # 3. 保留原姿态数据以便生成附加元数据
        pose_flat = pose_all.reshape(pose_all.shape[0], -1)

        # 4. 检查帧数是否匹配
        if pose_all.shape[0] != frame_size:
            print(f"Warning: Frame count mismatch for {seq_id}. Pose: {pose_all.shape[0]}, radar: {frame_size}")
            # 截取到较小值
            min_frames = min(pose_all.shape[0], frame_size)
            global_orient = global_orient[:min_frames]
            body_pose = body_pose[:min_frames]
            trans_all = trans_all[:min_frames]
            betas = betas[:min_frames]
            pose_flat = pose_flat[:min_frames]
            data_ori = data_ori[:min_frames]
            frame_size = min_frames

        # 创建SMPLX参数字典用于关节提取 - 使用轴角表示
        smplx_params = {
            'transl': trans_all,           # 平移 (batch_size, 3)
            'betas': betas,                # 体型参数 (batch_size, 10)
            'global_orient': global_orient, # 全局旋转-轴角表示 (batch_size, 3)
            'body_pose': body_pose,        # 身体姿态-轴角表示 (batch_size, 21*3)
        }
    except Exception as e:
        print(f"Error processing pose data for {seq_id}: {e}")
        return None

    # 使用SMPLX模型提取关节位置
    # joints = None
    # smplx_params_long = None
    # 只有第一次创建模型
    if not hasattr(process, 'smplx_model') or process.smplx_model is None:
        process.smplx_model = smplx.create(
            model_path='data',
            model_type="smplx",
            gender='neutral',
            flat_hand_mean=True,
            use_pca=False
        ).to(gpu_device)

    # 从SMPLX参数中提取关节位置
    joints = extract_joints_from_smplx_params(smplx_params, process.smplx_model, gpu_device)

    # 创建与RoHM格式相同的SMPLX参数长向量 - 使用轴角表示而不是旋转矩阵
    # 在连接前再次检查所有数组的形状
    print(f"Before concatenation shapes: pose_axis_angle={pose_axis_angle.shape}, trans_all={trans_all.shape}, betas={betas.shape}")

    # 确保所有数组都是同样的帧数
    frame_count = pose_axis_angle.shape[0]
    # 如果betas仍然是错误的形状，再次展开
    if len(betas.shape) == 1 or betas.shape[0] != frame_count:
        print(f"Re-expanding betas from {betas.shape} to ({frame_count}, {10 if len(betas.shape)==1 else betas.shape[1]})")
        if len(betas.shape) == 1:
            betas = np.tile(betas[None, :], (frame_count, 1))
        else:
            betas = np.tile(betas[0:1], (frame_count, 1))

    # 现在所有数据都不应该有形状问题
    smplx_params_long = np.concatenate(
        [pose_axis_angle, trans_all, betas],
        axis=1
    )
    print(f"Final SMPLX params shape: {smplx_params_long.shape}")

    # 处理结果存储 - 改为序列形式，包含关节数据
    sequence_data = {
        'front': [],
        'bird': [],
        'side': [],
        'doppler': [],
        'pose': pose_axis_angle,  # 存储轴角表示的完整序列姿态
        'trans': trans_all,  # 存储完整序列的平移
        'betas': betas,
        'action_name': seq_id,  # 使用序列ID代替动作名称
        'frame_count': frame_size,
        'joints': joints,  # 存储关节位置数据
        'smplx_params': smplx_params_long  # 存储完整SMPLX参数
    }

    piece_size = frame_size // piece_length
    pbar = tqdm(range(piece_size), desc=f'Processing sequence {seq_id}', dynamic_ncols=True, leave=False, position=1)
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

    # 确保所有数据长度一致
    sequence_data['front'] = np.array(sequence_data['front'])
    sequence_data['bird'] = np.array(sequence_data['bird'])
    sequence_data['side'] = np.array(sequence_data['side'])
    sequence_data['doppler'] = np.array(sequence_data['doppler'])

    return sequence_data

# ------------------------------
# 主函数：分配文件到各线程处理
# ------------------------------
# 从.dat文件加载姿态数据 - 简化版本
def load_dat_file(file_path):
    """直接使用np.load加载.dat文件，保持与vis.py相同的加载方式"""
    try:
        data = np.load(file_path)
        print(f"Loaded data from {file_path}, shape: {data.shape}")
        return data
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="处理mmWave毫米波雷达IF信号数据生成数据集")
    parser.add_argument('--dataset_name', type=str, default=DEFAULT_DATASET_NAME,
                        help='数据集名称，用于保存输出')
    parser.add_argument('--if_path', type=str, default=DEFAULT_IF_LOCATION,
                        help='IF信号路径')
    parser.add_argument('--mesh_path', type=str, default=DEFAULT_MESH_LOCATION,
                        help='姿态数据目录')
    parser.add_argument('--output_root', type=str, default=DEFAULT_OUT_LOCATION,
                        help='输出根目录')
    parser.add_argument('--gpu', type=str, default="3",
                        help='使用的GPU ID')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    # 解析命令行参数
    args = parse_args()

    # 设置GPU
    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # 设置路径
    if_location = args.if_path
    mesh_location = args.mesh_path
    out_location = args.output_root
    dataset_name = args.dataset_name

    print(f"Processing dataset: {dataset_name}")
    print(f"IF signal path: {if_location}")
    print(f"Mesh data directory: {mesh_location}")
    print(f"Output directory: {out_location}")

    steer_mat, r_idx_mat = cal_steering_matrix(antenna_size, x_bin_size, y_bin_size, z_bin_size, y_bin_begin, bin_len)

    # 创建输出目录
    os.makedirs(out_location, exist_ok=True)

    radar_files = glob.glob(os.path.join(if_location, "*.npy"))
    radar_files.sort()
    print("Total files found:", len(radar_files))

    global_progress.total = len(radar_files)
    global_progress.refresh()

    # 修改数据项分配方式 - 适用于真实数据文件命名格式
    gpu_count = torch.cuda.device_count()
    data_items = []
    for file_idx, path in enumerate(radar_files):
        seq_id = os.path.basename(path).split('.')[0]  # 提取序列ID (如's101')
        gpu_id = file_idx % gpu_count
        data_items.append([path, out_location, seq_id, gpu_id])

    print("Total tasks:", len(data_items))
    print(f"Available GPUs: {gpu_count}")

    # 序列索引计数器 - 从已有序列数量开始计数，避免覆盖
    # 创建数据集子目录
    dataset_dir = os.path.join(out_location, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    existing_sequences = glob.glob(os.path.join(dataset_dir, 'sequence_*'))
    sequence_idx = len(existing_sequences)
    print(f"Starting from sequence index: {sequence_idx} (found {sequence_idx} existing sequences)")
    # 尝试初始化一个全局SMPLX模型
    gpu_device = torch.device(f"cuda:{0}")
    print("Initializing global SMPLX model...")
    global_smplx_model = smplx.create(
        model_path='data',  # 默认路径，可能需要调整
        model_type="smplx",
        gender='neutral'
    ).to(gpu_device)
    print("SMPLX model initialized successfully.")

    # 处理每个文件，每个文件生成一个序列
    for data_item in tqdm(data_items, desc="Processing files", dynamic_ncols=True):
        sequence_data = process(data_item)
        if sequence_data is not None:
            # 使用命令行参数中指定的数据集名称
            # dataset_name变量已在main函数中设置
            # 保存为单个序列文件
            sequence_idx = save_sequence_data(sequence_data, sequence_idx, dataset_name)

        torch.cuda.empty_cache()

    print("All sequences processed and saved!")
