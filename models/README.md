# 四路 MAE

我让每路热图单独切块，四路可见图块进同一个编码器，再各自解码回对应的热图。输入字典用 `front`、`bird`、`side`、`doppler` 作为键。

- [multimodal_mae.py](multimodal_mae.py) 里的 `forward()` 返回重建损失、各路损失和掩码。`predict_heatmaps()` 会把预测值还原为热图，供 GAN 训练时使用。
- [multimodal_mae_pose.py](multimodal_mae_pose.py) 保留了三维关节回归头。`forward_pose3d()` 用于姿态微调。

想单独检查模型能不能吃进四路输入，可以先跑 [CPU 例子](../examples/)。
