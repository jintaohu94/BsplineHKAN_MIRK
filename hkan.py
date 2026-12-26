"""双精度标量哈密顿网络。状态顺序为 (p, q)。"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Hamiltonian(nn.Module):
    """子类给出 H(p,q)，求导得到动量和坐标的变化率。"""
    @torch.enable_grad()
    def time_derivative(self, x, create_graph=True):
        # MIRK 的中间级依赖参数，只对常量观测新建叶张量。
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        H = self(x)
        grad, = torch.autograd.grad(H, x, grad_outputs=torch.ones_like(H),
                                    create_graph=create_graph)
        dp, dq = grad.chunk(2, dim=-1)
        return torch.cat((-dq, dp), dim=-1)


class SplineLayer(nn.Module):
    """每条边一组 B 样条系数和一个可训练的缩放因子。"""
    def __init__(self, inputs, outputs, G, k, grid_range):
        super().__init__()
        lo, hi = grid_range
        if G < 1 or k < 2 or hi <= lo:
            raise ValueError("请检查网格区间数、样条次数和节点范围")
        self.spline_order = k
        dtype = torch.float64
        knots = torch.arange(-k, G+k+1, dtype=dtype)*((hi-lo)/G) + lo
        self.register_buffer("knots", knots.expand(inputs, -1).contiguous())

        # 按固定顺序初始化。基础权重只用于保持随机序列，不参与训练。
        gain = torch.sqrt(torch.tensor(2., dtype=dtype))
        nn.init.xavier_uniform_(torch.empty(outputs, inputs, dtype=dtype), gain=gain)
        values = torch.rand(G+1, inputs, outputs, dtype=dtype) - .5
        A = self.basis(self.knots.T[k:-k]).transpose(0, 1)
        coeff = torch.linalg.lstsq(A, values.transpose(0, 1)).solution
        self.spline_weights = nn.Parameter(coeff.permute(2, 0, 1).contiguous())
        self.spline_scales = nn.Parameter(torch.empty(outputs, inputs, dtype=dtype))
        nn.init.xavier_uniform_(self.spline_scales, gain=gain)

    def basis(self, x):
        x, t = x.unsqueeze(-1), self.knots
        b = ((x >= t[:, :-1]) & (x < t[:, 1:])).to(x.dtype)
        for j in range(1, self.spline_order+1):
            left = (x - t[:, :-j-1]) / (t[:, j:-1] - t[:, :-j-1])
            right = (t[:, j+1:] - x) / (t[:, j+1:] - t[:, 1:-j])
            b = left * b[:, :, :-1] + right * b[:, :, 1:]
        return b.contiguous()

    @property
    def _scaled_spline_weights(self):
        return self.spline_weights * self.spline_scales.unsqueeze(-1)

    def forward(self, x):
        return F.linear(self.basis(x).flatten(1), self._scaled_spline_weights.flatten(1))


class HKAN(Hamiltonian):
    def __init__(self, layers, G=10, k=3, grid_range=(-2., 2.), *, swap=False, init_key=None):
        super().__init__()
        dim, hidden, out = layers
        if dim % 2 or out != 1 or (swap and dim != 4):
            raise ValueError("请使用偶数维状态、标量输出，双摆重排仅适用于四维输入")
        self.swap = swap
        self.layers = nn.Sequential(SplineLayer(dim, hidden, G, k, grid_range),
                                    SplineLayer(hidden, 1, G, k, grid_range))
        if init_key is not None:
            self._use_start(init_key)

    @torch.no_grad()
    def _use_start(self, key):
        """只对原配置固定最小二乘求解的舍入差异。训练前的样条系数按层保存。"""
        path = Path(__file__).resolve().parent / "docs" / "initial_splines.npz"
        with np.load(path, allow_pickle=False) as arrays:
            names = [f"{key}_{i}" for i in range(len(self.layers))]
            if any(name not in arrays for name in names):
                return  # 新的种子、步长等配置使用本次生成的初值
            coeffs = [torch.from_numpy(arrays[name]) for name in names]
        # 结构、网格或随机数变化时保留用户的新初始化。两层一起验证，避免混用。
        weights = [layer.spline_weights for layer in self.layers]
        if all(w.shape == a.shape and torch.allclose(w, a, rtol=0, atol=1e-12)
               for w, a in zip(weights, coeffs)):
            for w, a in zip(weights, coeffs):
                w.copy_(a)

    def forward(self, x):
        # 双摆仅在网络内部按 (q1,q2,p1,p2) 输入特征，求导仍对外部 (p,q) 进行。
        return self.layers(x[:, [2, 3, 0, 1]] if self.swap else x)


class NumpySplineField:
    """复制训练完成的两层样条，在 CPU 上同时计算基函数和一阶导数。"""

    def __init__(self, model):
        self.swap = model.swap
        self.layers = []
        for layer in model.layers:
            knots = layer.knots.detach().cpu().numpy().copy()
            weights = layer._scaled_spline_weights.detach().cpu().numpy().copy()
            degree = int(layer.spline_order)
            if knots.ndim != 2 or weights.ndim != 3 or degree < 1:
                raise ValueError('Expected spline-only KAN layers with positive degree.')
            if knots.shape[1] - degree - 1 != weights.shape[-1]:
                raise ValueError('Knot and coefficient dimensions disagree.')
            self.layers.append((knots, weights, degree))
        self.input_dim = self.layers[0][1].shape[1]
        if len(self.layers) != 2 or self.input_dim % 2 or self.layers[-1][1].shape[0] != 1:
            raise ValueError('Expected a two-layer scalar HKAN with an even state dimension.')

    @staticmethod
    def _layer(x, data, derivatives=True):
        knots, weights, degree = data
        q = x[..., None]
        basis = ((q >= knots[:, :-1]) & (q < knots[:, 1:])).astype(x.dtype)
        derivative = np.zeros_like(basis) if derivatives else None
        for k in range(1, degree + 1):
            left_den = knots[:, k:-1] - knots[:, :-(k+1)]
            right_den = knots[:, k+1:] - knots[:, 1:-k]
            left = (q - knots[:, :-(k+1)]) / left_den
            right = (knots[:, k+1:] - q) / right_den
            if derivatives:
                derivative = (basis[:, :, :-1] / left_den
                              + left * derivative[:, :, :-1]
                              - basis[:, :, 1:] / right_den
                              + right * derivative[:, :, 1:])
            basis = left * basis[:, :, :-1] + right * basis[:, :, 1:]
        value = np.einsum('nid,oid->no', basis, weights, optimize=False)
        jacobian = np.einsum('nid,oid->noi', derivative, weights, optimize=False) if derivatives else None
        return value, jacobian

    def hamiltonian(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError('Expected an (N,input_dim) state array.')
        if self.swap:
            x = x[:, [2, 3, 0, 1]]
        hidden, _ = self._layer(x, self.layers[0], derivatives=False)
        value, _ = self._layer(hidden, self.layers[1], derivatives=False)
        return value

    def gradient(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError('Expected an (N,input_dim) state array.')
        if self.swap:
            x = x[:, [2, 3, 0, 1]]
        hidden, inner_jacobian = self._layer(x, self.layers[0])
        _, outer_jacobian = self._layer(hidden, self.layers[1])
        grad = np.einsum('nok,nki->noi', outer_jacobian, inner_jacobian, optimize=False)[:, 0, :]
        return grad[:, [2, 3, 0, 1]] if self.swap else grad

    def __call__(self, x):
        grad = self.gradient(x)
        d = grad.shape[1]//2
        return np.concatenate([-grad[:, d:], grad[:, :d]], axis=-1)
