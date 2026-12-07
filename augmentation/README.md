# 热图增强

我在仿真图上试过几种扰动。模糊是为了模拟能量扩散，重影用偏移、衰减后的回波近似多径，峰值扰动则只动强响应附近。

| 要试的变化 | 脚本 |
| --- | --- |
| 模糊、噪声 | [npy_gaussianblur.py](npy_gaussianblur.py)、[npy_gaussiannoise.py](npy_gaussiannoise.py) |
| 重影、峰值扰动 | [npy_ghost.py](npy_ghost.py)、[npy_peakgaussian.py](npy_peakgaussian.py) |
| 直方图匹配、锐化 | [npy_histogram1.py](npy_histogram1.py)、[npy_sharpened.py](npy_sharpened.py) |

这里主要是直接读写 `.npy` 的离线脚本，跑之前看一下文件里的输入和输出目录。训练时想随步数逐渐增加模糊或重影的概率，我在 [GAN 训练入口](../training/train_mae_gan.py) 里留了 `--augment blur` 和 `--augment ghost`。
