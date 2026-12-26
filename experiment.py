"""轨道采样、训练和标量哈密顿量评价。"""
from copy import deepcopy
from pathlib import Path
import csv

import numpy as np
import torch
from scipy.integrate import odeint, solve_ivp

from hkan import NumpySplineField
from mirk import gauss4, residual


def select_device(use_gpu):
    if use_gpu and torch.cuda.is_available():
        print("训练设备", torch.cuda.get_device_name(0))
        return "cuda"
    print("CUDA 不可用，使用 CPU 训练。" if use_gpu else "使用 CPU 训练。")
    return "cpu"


def grid(T, h):
    """含两个端点，并保持指定的采样步长。"""
    if h <= 0 or T <= 0 or not np.isclose(round(T/h)*h, T, rtol=0, atol=1e-12):
        raise ValueError("步长应为正数且整除时间区间")
    return h*np.arange(round(T/h)+1)


def lsoda(field, initial, time):
    states, info = odeint(lambda y, t: field(y), initial, time, full_output=True)
    if info["message"] != "Integration successful." or not np.isfinite(states).all():
        raise RuntimeError(info["message"])
    return states


def reference(field, initial, time, *, pendulum=False):
    """独立的 DOP853 参考解。双摆保留求解器内部的特征顺序，输出统一为 (p,q)。"""
    initial = np.asarray(initial, dtype=float)
    if pendulum:
        order = [2, 3, 0, 1]
        initial = initial[order]
        def rhs(t, x):
            return field(x[order])[order]
    else:
        def rhs(t, x):
            return field(x)
    sol = solve_ivp(rhs, (time[0], time[-1]), initial, method="DOP853",
                    t_eval=time, rtol=1e-12, atol=1e-14, max_step=np.inf if pendulum else .05)
    if not sol.success or len(sol.t) != len(time) or not np.isfinite(sol.y).all():
        raise RuntimeError(sol.message)
    return sol.y.T[:, order] if pendulum else sol.y.T


class TrainStep:
    """返回更新前的损失。只有双摆按该损失保留最佳参数。"""
    def __init__(self, model, optimizer, states, h, method, *, order="standard"):
        self.model, self.optimizer = model, optimizer
        self.states = torch.as_tensor(states, dtype=torch.float64, device=next(model.parameters()).device)
        self.h, self.method, self.order = h, method, order
        self.best_loss, self.best_state, self.best_epoch = np.inf, None, None
        self.updates = 0

    def loss(self):
        r = residual(self.model, self.states, self.h, self.method, order=self.order)
        if self.order == "pendulum":
            r = r[:, [2, 3, 0, 1]]    # 保持双摆各分量平方和的计算顺序
            return (r*r).sum(-1).mean()/self.h**2
        return torch.nn.functional.mse_loss(r, torch.zeros_like(r))

    def __call__(self):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss()
        value = loss.item()
        if not np.isfinite(value):
            raise FloatingPointError(f"{self.method} 第 {self.updates+1} 轮损失异常")
        if self.order == "pendulum" and value < self.best_loss:
            self.best_loss = value
            self.best_epoch = self.updates   # 已完成的更新数，从 0 计
            self.best_state = deepcopy(self.model.state_dict())
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        return value

    def finish(self):
        if not self.updates:
            raise ValueError("至少训练一轮")
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        return self.model.cpu().eval()


def fit(initial_model, states, h, method, *, steps, lr, eps, device, order):
    """格式对照复用同一份初始权重，每组独立初始化 Adam。"""
    model = deepcopy(initial_model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(.9, .999), eps=eps)
    update = TrainStep(model, optimizer, states, h, method, order=order)
    for _ in range(steps):
        update()
    final_loss = update.best_loss if order == "pendulum" else update.loss().item()
    return update.finish(), final_loss


def metrics(model, truth, field):
    """参考轨道上的 Hθ、向量场相对误差和 Hθ 总体方差。"""
    param = next(model.parameters())
    x = torch.as_tensor(truth, dtype=param.dtype, device=param.device)
    with torch.no_grad():
        H = model(x).cpu().numpy().ravel()
    learned = model.time_derivative(x, False).detach().cpu().numpy()
    exact = field(truth)
    error = np.linalg.norm(learned-exact)/np.linalg.norm(exact)
    variance = np.var(H-H.mean() if truth.shape[-1] == 2 else H, ddof=0)
    if not np.isfinite([error, variance]).all():
        raise FloatingPointError("参考轨道指标出现非有限值")
    return H, error, variance


def predict_pair(model, initial, time, truth, coarse_t, fine_t):
    """两套 Gauss 网格都取回相同的评价时刻，以细网格作图和报告误差。"""
    field = NumpySplineField(model)
    results = []
    for ts in (coarse_t, fine_t):
        stride, rem = divmod(len(ts)-1, len(time)-1)
        if not stride or rem or not np.allclose(ts[::stride], time, rtol=0, atol=1e-12):
            raise ValueError("Gauss 预测和参考时刻没有对齐")
        results.append(gauss4(field, initial, ts)[::stride])
    coarse, fine = results
    scale = np.linalg.norm(truth)
    return fine, np.linalg.norm(fine-truth)/scale, np.linalg.norm(fine-coarse)/scale


def show_table(headers, rows, name=None):
    """在 Notebook 中显示表格，选择导出时另存 CSV。"""
    from IPython.display import Markdown, display
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"
    display(Markdown("\n".join([line(headers), line(["---"]*len(headers)), *map(line, rows)])))
    if name:
        out = Path("results") / (name + ".csv")
        out.parent.mkdir(exist_ok=True)
        with out.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)
