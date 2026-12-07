# 从 IF 信号生成四路热图

我先对 IF 数据做距离 FFT，再沿 chirp 维去掉静态杂波。之后分成两支，MVDR 生成前视、俯视和侧视图，多普勒 FFT 生成距离–多普勒图。保存时用同一个序列和帧编号对齐四路热图。

- [仿真批处理](main_3dmvdr_seq_smplx.py) 读取仿真 IF 和对应的姿态文件，按序列写出热图及标注。
- [实测批处理](main_3dmvdr_seq_smplx_real.py) 可用 `--if_path`、`--mesh_path`、`--output_root` 指定输入和输出。
- [仿真 IF 转换](if2mvdr.py) 和 [实测 IF 转换](if2mvdr_r.py) 是早期脚本，数据路径写在文件开头。

输出的四个数组是 `front.npy`、`bird.npy`、`side.npy` 和 `doppler.npy`。有姿态标注的批处理还会保存 `metadata.pt`。这些脚本按原采集参数写的，换数据时先核对天线数、chirp 数和每个 chirp 的采样点数。
