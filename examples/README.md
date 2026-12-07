# 在 CPU 上跑一次 MAE

我用 [mae_smoke.py](mae_smoke.py) 检查四路输入能不能进模型、掩码形状对不对。从仓库根目录运行下面两行就够了。

~~~bash
python -m pip install torch einops
python -m examples.mae_smoke
~~~

脚本会生成两组随机热图，分别打印总重建损失、各路损失和掩码形状。不需要实测数据或模型权重。
