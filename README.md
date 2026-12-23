# BsplineHKAN_MIRK

只观察单摆在 $0 \leq t \leq 10$ 时的运动，能预测它到 $t = 80$ 时的摆角吗？这个项目用基于 B 样条的 Kolmogorov–Arnold 网络（KAN）从离散轨迹中学习微分方程的右端项，再用学到的方程预测后续轨迹。

## 先跑一个单摆

在独立的 Python 环境中运行以下命令。SciPy 会在本地生成样本，无需下载数据集。

```sh
git clone https://github.com/jintaohu94/BsplineHKAN_MIRK.git
cd BsplineHKAN_MIRK
python -m pip install torch numpy scipy matplotlib jupyterlab
python -m jupyterlab Pendulum.ipynb
```

1. 打开 [Pendulum.ipynb](Pendulum.ipynb)，依次运行前两个代码单元。代码从初值 `[0.1, 0]` 出发，在 `[0, 10]` 上取 1,000 个样本，训练 2,000 次。检查环境时可先把第二个代码单元的 `steps` 改为 `10`，正式训练时恢复为 `2000`。
2. 运行第三个代码单元查看损失曲线，再运行第四个，分别用原方程和学习到的方程在 `[0, 80]` 上积分。
3. 在第四个代码单元后插入以下代码。这里用测试时刻对应的参考轨迹 `y_np2` 计算误差。原单元打印的 `x1_loss` 和 `x2_loss` 用的是训练区间的 `y_np`，两组时间点并不对齐。

```python
error = np.abs(learned_X_star - y_np2)
print("两个状态分量的最大绝对误差", error.max(axis=0))

plt.figure(figsize=(9, 3))
plt.plot(test_np, y_np2[:, 0], label="Reference")
plt.plot(test_np, learned_X_star[:, 0], "--", label="KAN")
plt.axvline(t_np[-1], color="gray", linestyle=":", label="End of training data")
plt.xlabel("t")
plt.ylabel("x(t)")
plt.legend()
plt.show()
```

灰色竖线标出训练区间的终点。沿着时间轴向右看，观察预测曲线和参考曲线的波峰是否逐渐错开。

这段绘图代码只用 Matplotlib。原笔记本最后一个单元通过 [plotting.py](plotting.py) 调用 LaTeX，未安装 LaTeX 时可跳过。单摆示例的测试环境为 Python 3.9.15、PyTorch 2.3.1、NumPy 1.23.5、SciPy 1.10.1 和 Matplotlib 3.6.2。

## 对照实验

每行的两个笔记本使用同一动力系统。左侧实验用相邻状态的中点构造残差，右侧实验在此基础上加入逆修正微分方程（IMDE）的导数修正项。

| 系统 | 中点残差 | IMDE 修正 |
| --- | --- | --- |
| 单摆 | [Pendulum](Pendulum.ipynb) | [Pendulum_IMDE](Pendulum_IMDE.ipynb) |
| 简谐振子 | [Harmonic](Harmonic.ipynb) | [Harmonic_IMDE](Harmonic_IMDE.ipynb) |
| 双摆 | [Double_pendulum](Double_pendulum.ipynb) | [Double_pendulum_IMDE](Double_pendulum_IMDE.ipynb) |
| Hénon–Heiles | [Henon_Heiles](Henon_Heiles.ipynb) | [Henon_Heiles_IMDE](Henon_Heiles_IMDE.ipynb) |
| Fermi–Pasta–Ulam | [Fermi_Pasta_Ulam](Fermi_Pasta_Ulam.ipynb) | [Fermi_Pasta_Ulam_IMDE](Fermi_Pasta_Ulam_IMDE.ipynb) |

## 训练目标

[BKAN.py](BKAN.py) 中的 `SplineLinearLayer` 用来构建向量场 $f_\theta$。给定步长 $h$ 和相邻的两个观测状态 $y_n$ 与 $y_{n+1}$，[RKBucther.py](RKBucther.py) 的 `net_Y` 计算中点残差

$$
r_n = y_{n+1} - y_n - h f_\theta\left(\frac{y_n + y_{n+1}}{2}\right).
$$

训练时最小化残差各分量的均方值，无需提供导数标签。带 `_IMDE` 的笔记本使用 [IMDE.py](IMDE.py) 计算雅可比矩阵、海森矩阵及相应的修正项。

[MIT 许可证](LICENSE)
