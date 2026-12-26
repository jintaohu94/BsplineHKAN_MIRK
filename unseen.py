"""未见初值的轨迹预测、能量对齐与跨种子统计。"""
import numpy as np
import torch

from hkan import NumpySplineField
from mirk import gauss4


def evaluate(model, states, initials, time, truth, energy, field,
             fine_step=.0025, coarse_step=.005, *, offset_from_train):
    """评价单个模型。轨道、时刻和状态分量分别沿第 0、1、2 轴排列。"""
    dim = truth.shape[-1]
    x = truth.reshape(-1, dim)
    tx = torch.tensor(x, dtype=torch.float64)
    learned_h = model(tx).detach().numpy().reshape(truth.shape[:2])
    learned_f = model.time_derivative(tx, False).detach().numpy().reshape(truth.shape)
    fast = NumpySplineField(model)
    if not np.allclose(fast(x), learned_f.reshape(-1, dim), atol=1e-9, rtol=0):
        raise RuntimeError("样条向量场与自动微分结果不一致")

    # 谐振子逐轨道判断收敛，Hénon–Heiles 对整批轨道统一判断。
    independent = dim == 2
    curves = []
    for step in (fine_step, coarse_step):
        if step <= 0 or len(time) < 2:
            raise ValueError("预测步长须为正，评价网格至少包含两个时刻")
        count = round(time[-1] / step)
        stride = round((time[1] - time[0]) / step)
        times = step * np.arange(count + 1)
        if (stride < 1 or count != stride * (len(time) - 1)
                or not np.allclose(times[::stride], time, atol=1e-12, rtol=0)):
            raise ValueError("各评价时刻都应落在两套预测网格上")
        path = gauss4(fast, initials, times, independent=independent,
                      fixed_step=None if independent else step)
        curves.append(path[:, ::stride])
    predicted, coarse = curves
    if predicted.shape != truth.shape or coarse.shape != truth.shape:
        raise ValueError("预测与参考轨道的形状不一致")

    # 每个模型只校准一个加性常数，所有测试轨道共用。
    true_h, true_f = energy(truth), field(truth)
    if offset_from_train:
        train = states.reshape(-1, dim)
        offset = np.mean(fast.hamiltonian(train).ravel() - energy(train))
    else:
        offset = np.mean(learned_h - true_h)
    difference = learned_h - true_h - offset

    # 单条轨道的相对误差包含全部状态分量。
    norm = np.linalg.norm
    scale = norm(truth, axis=(1, 2))
    ey = norm(predicted - truth, axis=(1, 2)) / scale
    ef = norm(learned_f - true_f, axis=(1, 2)) / norm(true_f, axis=(1, 2))
    halving = norm(coarse - predicted, axis=(1, 2)) / scale
    run = dict(time=time, truth=truth, predicted=predicted, coarse_predicted=coarse,
               H_reference_true=true_h, H_reference_learned=learned_h,
               f_reference_learned=learned_f, energy_offset=offset,
               E_y=ey, E_f=ef, energy_RMSE=np.sqrt(np.mean(difference**2, axis=1)),
               step_halving=halving)

    # 汇总 E_f 和 E_H 时先合并五条轨道，再计算相对范数。
    summary = dict(E_f=float(norm(learned_f - true_f) / norm(true_f)),
                   E_H=float(norm(difference) / norm(true_h - true_h.mean())),
                   energy_RMSE=float(np.sqrt(np.mean(difference**2))),
                   mean_E_y=float(ey.mean()), max_E_y=float(ey.max()),
                   fraction_E_y_le_0_05=float(np.mean(ey <= .05)),
                   step_halving_max=float(halving.max()))
    if not all(np.isfinite(v).all() for v in (*run.values(), *summary.values())):
        raise FloatingPointError("未见初值评价出现非有限值，请检查参考轨道与积分结果")
    return run, summary


def table_rows(runs):
    """按初值顺序给出 H₀、能量 RMSE × 10³、跨种子的 E_y 均值和最大值。"""
    h0 = runs[0]["H_reference_true"][:, 0]
    rmse = np.stack([run["energy_RMSE"] for run in runs])
    ey = np.stack([run["E_y"] for run in runs])
    return np.column_stack((h0, rmse.mean(axis=0) * 1e3, ey.mean(axis=0), ey.max(axis=0)))
