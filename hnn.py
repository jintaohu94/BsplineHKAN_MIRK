"""Hénon–Heiles 的全连接哈密顿网络对照。"""
import numpy as np
import torch
from torch import nn

from hkan import Hamiltonian, HKAN
from experiment import TrainStep, grid, lsoda, metrics, reference


class MLPHNN(Hamiltonian):
    def __init__(self, layers=(4, 105, 1)):
        super().__init__()
        dim, width, out = layers
        if dim % 2 or out != 1:
            raise ValueError("输入为偶数维正则变量，输出为标量 H")
        self.net = nn.Sequential(nn.Linear(dim, width, dtype=torch.float64),
                                 nn.Tanh(), nn.Linear(width, out, dtype=torch.float64))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)


def compare_hnn(field, y0, *, T, test_steps, step_sizes, seeds, checkpoints,
                layers, hnn_layers, G, k, grid_range, lr, eps, device, fix_init=False):
    """固定 SymmMIRK4。每组只训练一次，按更新次数记录两种网络的指标。"""
    if not seeds or not checkpoints or min(checkpoints) <= 0:
        raise ValueError("请给出初始化种子和正的更新次数")
    rows, records = [], {}
    for h in step_sizes:
        observed_t = grid(T, h)
        train = lsoda(field, y0, observed_t)
        test_t = np.linspace(0., T, test_steps)
        query = np.unique(np.concatenate((observed_t, test_t)))
        truth = reference(field, y0, query)[np.searchsorted(query, test_t)]
        for seed in seeds:
            for kind in ("HKAN", "MLP-HNN"):
                torch.manual_seed(seed)
                np.random.seed(seed)
                if kind == "HKAN":
                    key = f"compare_{h:g}_{seed}" if fix_init else None
                    net = HKAN(layers, G, k, grid_range, init_key=key)
                else:
                    net = MLPHNN(hnn_layers)
                net.to(device)
                optimizer = torch.optim.Adam(net.parameters(), lr=lr, eps=eps)
                step = TrainStep(net, optimizer, train, h, "SymmMIRK4", order="endpoint")
                for epoch in range(1, max(checkpoints)+1):
                    step()
                    if epoch in checkpoints:
                        _, ef, var = metrics(net, truth, field)
                        records[h, epoch, kind, seed] = (ef, var)
                size = sum(p.numel() for p in net.parameters() if p.requires_grad)
                print(f"h={h:g}，seed={seed}，{kind}，参数量 {size}，完成 {max(checkpoints)} 次更新")
        for epoch in checkpoints:
            row = [h, epoch]
            for kind in ("HKAN", "MLP-HNN"):
                values = [records[h, epoch, kind, s] for s in seeds]
                row.extend(np.mean(values, axis=0))
            rows.append(row)
    return rows, records
