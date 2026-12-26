# 实验设置

| 入口 | 实验 | 对应图表 |
| --- | --- | --- |
| [Harmonic](../Harmonic.ipynb) | 单轨道逼近与六种格式 | 图 2–3 |
| [Harmonic_Unseen](../Harmonic_Unseen.ipynb) | 四条训练轨道，五个未见初值 | 表 1、图 4–5 |
| [Henon_Heiles](../Henon_Heiles.ipynb) | 单轨道逼近与六种格式 | 图 6–7 |
| [Henon_Heiles 末尾](../Henon_Heiles.ipynb) | 固定 SymmMIRK4 比较 HKAN 与 MLP-HNN | 表 2 |
| [Henon_Heiles_Unseen](../Henon_Heiles_Unseen.ipynb) | 四条训练轨道，五个未见初值 | 表 3、图 8–9 |
| [Double_pendulum](../Double_pendulum.ipynb) | 三种格式，从 0 连续积分到 200 | 图 10–12 |

状态先动量、后坐标。网络输出标量 $H_\theta$，由 $(-\nabla_q H_\theta,\nabla_p H_\theta)$ 给出向量场。所有实验均使用双精度、3,000 次 Adam 更新。默认采用单线程 CPU。设置 `USE_GPU = True` 可使用 CUDA，浮点运算顺序可能影响结果。

默认打开格式对照和 Hénon–Heiles 的网络对照。只跑单个格式时，将 `COMPARE` 和该算例中提供的 `COMPARE_HNN` 设为 `False`。

`FIX_INIT = True` 时，从 [initial_splines.npz](initial_splines.npz) 读取两层 B 样条的初始系数。文件只包含训练前的系数。程序先按种子初始化，只有两层形状一致且系数的最大绝对差都不超过 10⁻¹² 时，才固定这些舍入差异。更换层宽或种子时会保留新生成的初值。设置 `FIX_INIT = False` 可完全使用当次最小二乘求解结果。

- 谐振子与 Hénon–Heiles 使用最后一次更新的参数。打开 `COMPARE` 比较两档步长的能量方差，只对步长 0.1 的模型比较轨迹。单轨道能量图用训练状态对齐加性常数。
- `COMPARE_HNN` 独立控制网络对照。两种网络都拟合标量能量，使用相同观测和训练格式。结果按种子 0、1、2 取均值。Hénon–Heiles 的 `SYNC_HNN = True` 在固定初值时让 SymmMIRK4 与网络对照按步长、种子同步训练前的样条系数，独立从头训练。设为 `False` 可让六种格式使用逐位相同的初始权重。
- 未见初值实验均在 0 至 5 上评价。谐振子的能量偏移由训练状态确定，Hénon–Heiles 由五条测试参考轨道合并确定。偏移只用于能量评价，轨迹图固定展示种子 42。
- 双摆仅按更新前的训练损失选择参数，使用步长 0.01 的经典 RK4 连续积分，100 以后为延续段。相对轨迹误差分别在 [0, 100]、(100, 200] 和全区间计算，分界处不重新给定初值。

`SAVE = True` 导出 PDF、600 dpi PNG 和适用的 CSV 表格。默认只在笔记本内展示，不生成训练权重和中间数据。

## 已保存的结果

笔记本中的曲线和表格来自单线程 CPU 复跑。运行环境为 Python 3.11.15、PyTorch 2.13.0、NumPy 2.4.6、SciPy 1.17.1 和 Matplotlib 3.11.1。

图 2–10 的作图数据与存档一致，表 1–3 的指标在显示精度内一致。双摆图 11、12 的轨迹略有差异。下表列出从同一初值连续积分到 200 的相对轨迹误差。

| 训练格式 | 存档 | 当前输出 |
| --- | ---: | ---: |
| Midpoint | 0.208815 | 0.208815 |
| MIRK4 | 0.512032 | 0.511741 |
| SymmMIRK4 | 0.450516 | 0.444346 |
