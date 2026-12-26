"""已知端点构造 MIRK 残差，正向预测使用两级 Gauss 法或经典 RK4。"""
import numpy as np
import torch

METHODS = ("Midpoint", "Trapezoidal", "MIRK2", "MIRK3", "MIRK4", "SymmMIRK4")
PENDULUM_METHODS = ("Midpoint", "MIRK4", "SymmMIRK4")


def method_coefficients(scheme):
    if scheme == 'Midpoint':
        v, b, Xi = [1/2], [1.0], [[0.0]]
    elif scheme == 'Trapezoidal':
        v, b, Xi = [0.0, 1.0], [1/2, 1/2], [[0.0, 0.0], [0.0, 0.0]]
    elif scheme == 'MIRK2':
        v, b, Xi = [1.0, 7/27], [1/4, 3/4], [[0.0, 0.0], [2/27, 0.0]]
    elif scheme == 'MIRK3':
        v, b, Xi = [1.0, 5/9], [1/4, 3/4], [[0.0, 0.0], [-2/9, 0.0]]
    elif scheme == 'MIRK4':
        v, b = [1.0, 3/4, 2.0], [1/6, 2/3, 1/6]
        Xi = [[0.0, 0.0, 0.0], [-1/4, 0.0, 0.0], [0.0, -2.0, 0.0]]
    elif scheme == 'SymmMIRK4':
        v, b = [0.0, 1.0, 1/2], [1/6, 1/6, 2/3]
        Xi = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1/8, -1/8, 0.0]]
    else:
        raise ValueError(scheme)
    return np.asarray(v), np.asarray(b), np.asarray(Xi)


def residual(model, states, h, scheme, *, order="standard"):
    """输入 (时刻, 分量) 或 (轨道, 时刻, 分量)。先分窗再拉平，避免跨轨道配对。"""
    if states.ndim not in (2, 3) or states.shape[-2] < 2 or h <= 0:
        raise ValueError("需要正步长，每条轨道至少两个状态")
    d = states.shape[-1]
    u = states[..., :-1, :].reshape(-1, d)
    w = states[..., 1:, :].reshape(-1, d)
    f = model.time_derivative

    # 分别保留双摆、HH 及多轨道实验的级值与浮点累加顺序。
    if order == "pendulum":
        if scheme == "Midpoint":
            return w-u-h*f((u+w)/2)
        if scheme == "MIRK4":
            k1 = f(w)
            k2 = f(.25*u+.75*w-.25*h*k1)
            k3 = f(-u+2*w-2*h*k2)
            return w-u-h*(k1/6+2*k2/3+k3/6)
        if scheme == "SymmMIRK4":
            k1, k2 = f(u), f(w)
            k3 = f((u+w)/2+h*(k1-k2)/8)
            return w-u-h*(k1/6+k2/6+2*k3/3)
        raise ValueError(f"双摆可选 {PENDULUM_METHODS}")
    if order not in ("standard", "endpoint"):
        raise ValueError("不支持的残差计算顺序")
    if order == "endpoint" and scheme == "SymmMIRK4":
        k1, k2 = f(w), f(u)
        k3 = f((u+w)/2-h*k1/8+h*k2/8)
        return w-u-h*(k1/6+k2/6+2*k3/3)

    v, b, Xi = method_coefficients(scheme)
    stages = []
    for i in range(len(b)):
        y = (1-v[i])*u + v[i]*w
        for j in range(i):
            if Xi[i, j] != 0:
                y = y + h*Xi[i, j]*stages[j]
        stages.append(f(y))
    r = w-u
    for i in range(len(b)):
        r = r-h*b[i]*stages[i]
    return r


def gauss4(field, initials, times, *, independent=False, fixed_step=None,
           tol=1e-13, max_iter=100):
    """两级四阶 Gauss 法。多初值可逐条停止迭代，也可等整批收敛。"""
    times = np.asarray(times, dtype=float)
    steps = np.diff(times)
    if times.ndim != 1 or not steps.size or not np.all(steps > 0):
        raise ValueError("时间网格须严格递增")
    if fixed_step is not None and not np.allclose(steps, fixed_step, rtol=0, atol=1e-12):
        raise ValueError("给定的固定步长与网格不一致")
    z = np.asarray(initials, dtype=float)
    state = np.atleast_2d(z).copy()
    count, dim = state.shape
    curves = np.empty((count, len(times), dim))
    curves[:, 0] = state
    a = np.array([[.25, .25-np.sqrt(3)/6], [.25+np.sqrt(3)/6, .25]])
    for n, delta in enumerate(steps, 1):
        h = delta if fixed_step is None else fixed_step
        k = np.zeros((2, count, dim))
        ids = np.arange(count)
        for _ in range(max_iter):
            x1 = state[ids] + h*(a[0, 0]*k[0, ids] + a[0, 1]*k[1, ids])
            x2 = state[ids] + h*(a[1, 0]*k[0, ids] + a[1, 1]*k[1, ids])
            new = field(np.concatenate([x1, x2])).reshape(2, len(ids), dim)
            error = np.max(np.abs(new-k[:, ids]), axis=(0, 2))
            if not np.isfinite(error).all():
                raise FloatingPointError(f"第 {n} 步的 Gauss 级值异常")
            k[:, ids] = new
            if error.max() <= tol:
                break
            if independent:
                ids = ids[error > tol]
        else:
            raise RuntimeError(f"Gauss 迭代在第 {n} 步未收敛，轨道下标 {ids.tolist()}")
        state = state + h*(k[0]+k[1])/2
        if not np.isfinite(state).all():
            raise FloatingPointError(f"第 {n} 步的预测状态异常")
        curves[:, n] = state
    return curves[0] if z.ndim == 1 else curves


def rk4(model, initial, times, step):
    """从给定初值连续积分学习场，双摆用固定步长，不回填参考解。"""
    if len(times) < 2 or step <= 0 or not np.allclose(np.diff(times), step, atol=1e-12, rtol=0):
        raise ValueError("RK4 预测网格与步长不符")
    x = torch.as_tensor(initial, dtype=torch.float64).reshape(1, -1)
    pred = [x.numpy()]
    for i in range(1, len(times)):
        k1 = model.time_derivative(x, False)
        k2 = model.time_derivative(x+step*k1/2, False)
        k3 = model.time_derivative(x+step*k2/2, False)
        k4 = model.time_derivative(x+step*k3, False)
        x = (x+step*(k1+2*k2+2*k3+k4)/6).detach()
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"第 {i} 步的 RK4 预测异常")
        pred.append(x.numpy())
    return np.concatenate(pred)
