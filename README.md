# 毫米波雷达多视图热图重建与 Sim2Real

先用仿真热图训练 MAE，想看看它到了实测雷达数据上，还能不能补出被遮挡的回波。这份仓库从原始中频信号一路到四路热图和掩码重建，后面还有接上的 PatchGAN 训练代码。

[四路热图与 MAE](#从雷达信号到四路-mae) · [增强与 mmGAN](#从输入端增强到输出端对齐) · [运行方法](#运行方法)

## 仿真训练为什么难迁到实测

<p align="center"><img src="docs/thesis-sim-real.png" width="620" alt="左侧为仿真雷达热图，右侧为实测雷达热图。"></p>

*仿真（左）与实测（右），取自毕设图 1.1。*

实测图有更明显的背景纹理和旁瓣。峰值的位置、强度和周围的能量形态也会变。我关心的是模型能不能在这种情况下把回波结构补回来。

## 从雷达信号到四路 MAE

信号先统一做距离 FFT 和静态杂波抑制，再分成两支。空间支路用 MVDR 估计三维能量体，投影成前视、俯视和侧视图。速度支路做多普勒 FFT，得到距离–多普勒图。

![雷达 IF 信号生成四路热图的流程](docs/radar-processing-pipeline.png?v=5ef6227)

上图的同帧四路热图就是 MAE 的输入。每路独立切块和遮挡，只把四路的可见 token 拼给共享编码器。编码后按视图补入掩码 token、复原图块顺序，再分别解码。损失只算在被遮挡的位置。

![四路 MAE 的掩码、共享编码、位置复原和分路解码](docs/multiview-mae-reconstruction.png?v=5ef6227)

*两图的热图小样取自毕设图 4.2 中重建前的图像。掩码以一路前视热图为例。*

<details>
<summary>早期记下的增强对照</summary>

![五种仿真训练策略在实测图上的重建损失](docs/sim2real-augmentation-results.png)

我取了第 495,000–500,000 步范围内的 21 次实测验证记录。渐进重影组的平均损失是 0.001534，原始仿真组是 0.001550。这一栏按训练日志里的步数窗口统计，下面两张表来自毕设各自的实验对照。

</details>

## 从输入端增强到输出端对齐

毕设先比较了几种增强。高斯模糊模拟能量扩散，峰值扰动改变强响应附近的分布。表 4.1 和表 4.2 中，这两种增强的重建损失和 FID 都比无增强组低。

| 毕设的增强实验 | 重建损失 ↓ | FID ↓ |
| --- | ---: | ---: |
| 无增强 MAE | 0.00112 | 71.84 |
| 高斯模糊 | 0.00036 | 50.72 |
| 峰值区域扰动 | 0.00038 | 53.96 |

接下来，我把四路 MAE 当作生成器，每路接一个 PatchGAN。判别器看局部小块的回波形态。训练先做掩码重建，再逐步加大对抗损失权重，同时用 DoG 损失保留局部能量变化。

![使用 MAE 生成器和 PatchGAN 判别器的 mmGAN 训练流程](docs/thesis-mae-gan.png)

*mmGAN 的训练流程，取自毕设图 3.2。*

重建损失看实测图被遮挡的区域补得怎么样，FID 看仿真图的重建结果和实测图在特征分布上有多近。毕设表 4.3 报告了下面这组结果。

| 毕设的 mmGAN 实验 | 重建损失 ↓ | FID ↓ |
| --- | ---: | ---: |
| 基础 MAE | 0.0019 | 68.73 |
| mmGAN | **0.0017** | **55.86** |

![前视、侧视、俯视和多普勒热图的重建前后对照](docs/thesis-mae-gan-results.png)

*四路热图重建对照，取自毕设图 4.2。每组左图为重建前，右图为重建后。*

配图和表里的数据引自我指导的本科毕设。

## 运行方法

### 先在 CPU 上过一遍 MAE

~~~bash
python -m pip install torch einops
python -m examples.mae_smoke
~~~

我用随机热图检查输入尺寸和掩码。这个例子会打印四路损失和掩码形状。

### 有四路热图后再训练 PatchGAN

~~~bash
python -m pip install torch numpy einops scikit-image
python -m training.train_mae_gan \
  --sim-train data/sim/train \
  --real-train data/real/train \
  --real-val data/real/val \
  --output outputs/mae_gan.pth
~~~

每段序列放四个数组，`front.npy`、`bird.npy`、`side.npy`、`doppler.npy`。数组用 `[帧数, 高, 宽]`，数值归一化到 `[0, 1]`。按采集序列分开实测训练集和验证集，同一视图在各个划分中的尺寸要一致。训练参数和数据约定见 [training](training/)。

## 代码放在哪

| 目录 | 入口 |
| --- | --- |
| [radar_processing](radar_processing/) | 从原始 IF 信号生成四路热图。 |
| [augmentation](augmentation/) | 以前做离线增强时用的脚本。 |
| [models](models/) | 四路 MAE、可训练的热图输出和三维关节头。 |
| [training](training/) | 预训练、验证、PatchGAN 和姿态微调。 |
| [examples](examples/) | 用随机热图跑一次 MAE。 |
| [docs](docs/) | 首页配图、图源及上游说明。 |

## 上游代码

原始训练代码来自 Cheng Guo 的毫米波研究实现，见 [上游说明](docs/upstream_readme.md) 和 [MIT 许可证](docs/mae_license.txt)。相关上游项目为 [ScoreHMR](https://github.com/statho/ScoreHMR) 和 [RoHM](https://github.com/sanweiliti/RoHM)。
