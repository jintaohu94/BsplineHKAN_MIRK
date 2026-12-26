"""从内存中的轨迹与误差绘图。只有 finish 收到图名时才导出文件。"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterSciNotation, MaxNLocator, NullFormatter
import numpy as np


def style(tex=False):
    """默认使用 Matplotlib 数学字体，装有 LaTeX 时可手动启用。"""
    mpl.rcParams.update({
        "text.usetex": tex, "font.family": "serif", "mathtext.fontset": "cm",
        "font.serif": mpl.rcParamsDefault["font.serif"],
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "legend.fontsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": .75, "lines.linewidth": 1.1, "pdf.fonttype": 42,
    })


def finish(fig, name=None, formats=("pdf", "png")):
    """显示图片，导出时保护已经存在的同名文件。"""
    if name:
        folder = Path("figures")
        folder.mkdir(exist_ok=True)
        paths = [folder / f"{name}.{ext}" for ext in formats]
        for path in paths:
            if path.exists():
                raise FileExistsError(f"{path} 已存在，请更换图名")
        for path in paths:
            fig.savefig(path, dpi=600, bbox_inches=None)
    plt.show()


def training_loss(values):
    """单次训练用蓝线。传入字典时按标签绘制每次训练的实际损失。"""
    curves = values if isinstance(values, dict) else {"Train loss": values}
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, curve in curves.items():
        ax.plot(np.arange(1, len(curve) + 1), curve, label=str(label),
                color="b" if len(curves) == 1 else None)
    ax.set(title="Loss vs. Iteration", xlabel="Iteration", ylabel="Loss", yscale="log")
    ax.grid(True)
    ax.legend(loc="upper right", ncol=2 if len(curves) > 6 else 1)
    return fig


def _forecast(ax, split, end):
    if split is not None and split < end:
        ax.axvline(split, color="k", ls=":", lw=1)
        ax.axvspan(split, end, color="#A4DDD3", alpha=.3, zorder=-2)


def _legend(fig, ax, ncol):
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
               ncol=ncol, frameon=False)


def energy_plot(t, ref_energy, pred_energy, split=None):
    """在相同参考状态上比较 H 与减去常数偏移后的学习值。"""
    fig, ax = plt.subplots(figsize=(6.4, 2.6), layout="constrained")
    ax.plot(t, ref_energy, "r-", label="$H$")
    ax.plot(t, pred_energy, "k--", label="Aligned HKAN")
    _forecast(ax, split, t[-1])
    ax.set(xlabel="$t$", ylabel="$H(t)$")
    _legend(fig, ax, 2)
    return fig


def phase(t, ref, pred, labels=("$p$", "$q$"), split=None):
    """谐振子的时间序列与相图。"""
    fig, (ax, portrait) = plt.subplots(1, 2, figsize=(6.4, 3.0), layout="constrained")
    for j, color in enumerate(("r", "b")):
        ax.plot(t, ref[:, j], color, label=labels[j])
    ax.plot(t, pred[:, 0], "k--", label="HKAN")
    ax.plot(t, pred[:, 1], "k--")
    _forecast(ax, split, t[-1])
    ax.set(title="Trajectories", xlabel="$t$", ylabel=", ".join(labels))
    portrait.plot(*ref.T, "m", label="Reference phase")
    portrait.plot(*pred.T, "k--")
    portrait.set(title="Phase portrait", xlabel=labels[0], ylabel=labels[1])
    fig.legend(loc="outside lower center", ncol=4, frameon=False)
    return fig


def components(t, ref, pred, labels, split=None):
    """按状态顺序分行显示参考轨迹和预测。"""
    fig, axes = plt.subplots(len(labels), 1, sharex=True, figsize=(7.2, 4.2),
                             layout="constrained")
    for i, ax in enumerate(axes):
        ax.plot(t, ref[:, i], "r-", label="Reference")
        ax.plot(t, pred[:, i], "k--", label="HKAN")
        _forecast(ax, split, t[-1])
        ax.set_ylabel(labels[i])
    axes[-1].set_xlabel("$t$")
    _legend(fig, axes[0], 2)
    return fig


# 图形样式只在对应绘图函数内生效，不影响训练损失等其他图片。
_METRIC_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix", "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 8,
}
_TRAJECTORY_STYLE = {
    "font.family": "STIXGeneral", "legend.fontsize": 10,
    "axes.formatter.use_mathtext": True,
}


@mpl.rc_context({**_TRAJECTORY_STYLE, "axes.labelsize": 12, "axes.linewidth": .65,
                 "xtick.labelsize": 9, "ytick.labelsize": 9})
def pendulum(t, ref, pred, split=100.):
    """双摆每隔约 0.1 个时间单位取点绘图，灰色为延续预测区间。"""
    stride = max(1, round(.1 / (t[1] - t[0])))
    indices = np.unique(np.r_[0:len(t):stride, len(t)-1])
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(357.87/72, 202.76/72))
    fig.subplots_adjust(left=.144, right=.98, bottom=.185, top=.965, hspace=.40)
    for j, ax in enumerate(axes):
        if split is not None and split < t[-1]:
            ax.axvspan(split, t[-1], color=".8", zorder=0)
        ax.plot(t[indices], ref[indices, j], "r-", lw=.85)
        ax.plot(t[indices], pred[indices, j], "k--", lw=.85)
        ax.set_ylabel(f"$y_{j+1}$", labelpad=3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    axes[-1].set_xticks(np.linspace(t[0], t[-1], 9))
    axes[-1].set_xlabel("$t$", labelpad=4)
    return fig


@mpl.rc_context({**_METRIC_STYLE, "xtick.labelsize": 10, "ytick.labelsize": 10,
                 "legend.fontsize": 9, "axes.labelsize": 11, "axes.linewidth": .9})
def variance_bars(variance, methods, stepsizes, T, *, headroom=1.):
    """每种方法在同一参考轨道上评价。headroom 控制最高柱上方的留白。"""
    colors = ("#1f77b4", "#8fb0e0", "#ff7f0e", "#f7b57a", "#2ca02c", "#98df8a")
    values = np.array([[variance[h, m] for m in methods] for h in stepsizes])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("对数柱图需要有限正方差，请检查原始指标")
    fig, ax = plt.subplots(figsize=(460.942/72, 269.611/72))
    fig.subplots_adjust(left=.098, right=.985, bottom=.245, top=.975)
    x = np.arange(len(stepsizes)) * .32
    for i, method in enumerate(methods):
        offset = (i - (len(methods)-1)/2) * .04
        ax.bar(x + offset, values[:, i], .03, color=colors[i], edgecolor="k",
               linewidth=.6, label=method)
    low = 10.**np.floor(np.log10(values.min()))
    high = max(10.**np.ceil(np.log10(values.max())), headroom*values.max())
    if low == values.min():
        low /= 10
    ax.set_xticks(x, [f"$h={h:g}$" for h in stepsizes])
    ax.set(yscale="log", ylim=(low, high), ylabel=r"$\varepsilon_H$")
    ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10, labelOnlyBase=False))
    ax.minorticks_on()
    ax.tick_params(direction="in", which="both")
    ax.grid(axis="y", ls="--", alpha=.35)
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5] if len(methods) == 6 else range(len(methods))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], ncol=3,
               loc="lower center", bbox_to_anchor=(.54, .025), frameon=False,
               columnspacing=1.7, handletextpad=.7)
    return fig


@mpl.rc_context({**_TRAJECTORY_STYLE, "axes.linewidth": .8})
def comparison(t, ref, paths, labels):
    """依次显示六种训练格式，y 的分量顺序与输入轨迹一致。"""
    planar = ref.shape[1] == 2
    cols = min(len(paths), 2 if planar else 3)
    rows = (len(paths) + cols - 1) // cols
    panels = 1 if planar else 4
    fig, axes = plt.subplots(rows * panels, cols * (2 if planar else 1),
                             figsize=(736.64/72, rows * (2.598 if planar else 4.956)),
                             squeeze=False)
    if planar:
        fig.subplots_adjust(left=.058, right=.996, bottom=.128, top=.966, wspace=.35, hspace=.34)
    else:
        fig.subplots_adjust(left=.105, right=.993, bottom=.075, top=.969, wspace=.43, hspace=.88)
    ticks = np.linspace(t[0], t[-1], 5)
    for i, (name, pred) in enumerate(paths.items()):
        row, col = divmod(i, cols)
        if planar:
            ax, portrait = axes[row, 2*col:2*col+2]
            ax.plot(t, ref[:, 0], "r-", lw=1.2)
            ax.plot(t, ref[:, 1], "b-", lw=1.2)
            portrait.plot(*ref.T, "m-", lw=1.2)
            if pred is not None:
                ax.plot(t, pred, "k--", lw=1.2)
                portrait.plot(*pred.T, "k--", lw=1.2)
            ax.set(title=f"{name}: Trajectories", ylabel="$y_1,y_2$", xticks=ticks)
            portrait.set(title=f"{name}: Phase", ylabel="$y_2$")
            portrait.xaxis.set_major_locator(MaxNLocator(5))
            for panel in (ax, portrait):
                panel.yaxis.set_major_locator(MaxNLocator(5))
            if row == rows - 1:
                ax.set_xlabel("$t$")
                portrait.set_xlabel("$y_1$")
        else:
            block = axes[4*row:4*row+4, col]
            for j, panel in enumerate(block):
                panel.plot(t, ref[:, j], "r-")
                if pred is not None:
                    panel.plot(t, pred[:, j], "k--")
                panel.set_ylabel(f"$y_{j+1}$", labelpad=3)
                panel.set_xlabel("$t$", labelpad=2)
                panel.set_xticks(ticks)
                panel.yaxis.set_major_locator(MaxNLocator(3))
                panel.ticklabel_format(axis="y", scilimits=(-4, 4), useMathText=True)
            ax = block[0]
            ax.set_title(name, fontsize=12, pad=6)
        if pred is None:
            ax.text(.5, .5, "Gauss solve failed", ha="center", transform=ax.transAxes)
    if planar:
        handles = [Line2D([], [], color="r", lw=1.2, label="True $y_1$"),
                   Line2D([], [], color="b", lw=1.2, label="True $y_2$"),
                   Line2D([], [], color="m", lw=1.2, label="True Phase"),
                   Line2D([], [], color="k", ls="--", lw=1.2, label="Learned Model")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .012),
                   ncol=4, frameon=False)
    else:
        handles = [Line2D([], [], color="r", label="True"),
                   Line2D([], [], color="k", ls="--", label="Numerical")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.54, .009),
                   ncol=2, frameon=False, columnspacing=2.5, handlelength=2.8)
    return fig


def _limits(values, pad=.065):
    low, high = np.min(values), np.max(values)
    margin = max((high-low)*pad, 1e-8)
    return low - margin, high + margin


@mpl.rc_context(_TRAJECTORY_STYLE)
def unseen_trajectories(run):
    """固定种子的未见初值。谐振子画相图和 p(t)，HH 画 q1、q2 等比例投影。"""
    t, truth, predicted = run["time"], run["truth"], run["predicted"]
    planar = truth.shape[-1] == 2
    n = len(truth)
    fig, axes = plt.subplots(2 if planar else 1, n, squeeze=False,
                             figsize=(max(5, 460.942/72*n/5), (250 if planar else 150)/72))
    fig.subplots_adjust(left=.12, right=.982, bottom=.20 if planar else .30,
                        top=.89 if planar else .88, wspace=.45, hspace=.8)
    i = 0 if planar else 2
    for j, (y, pred) in enumerate(zip(truth, predicted, strict=True)):
        ax = axes[0, j]
        ax.plot(y[:, i], y[:, i+1], "r-", lw=1.05, label="Analytic reference" if planar else "Reference")
        ax.plot(pred[:, i], pred[:, i+1], "k--", lw=1.05, label="HKAN")
        ax.scatter(*y[0, i:i+2], color="#4472c4", s=13, zorder=4, label="Initial state")
        ax.set_title(f"IC{j+1}" if planar else f"IC {j+1}", pad=6)
        ax.set_xlabel("$p$" if planar else "$q_1$", labelpad=1)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        if planar:
            series = axes[1, j]
            series.plot(t, y[:, 0], "r-", lw=1.05)
            series.plot(t, pred[:, 0], "k--", lw=1.05)
            series.set(xlim=(t[0], t[-1]), xticks=np.linspace(t[0], t[-1], 3))
            series.set_xlabel("$t$", labelpad=2)
            series.margins(y=.065)
            ax.margins(.065)
        else:
            limits = _limits(np.r_[y[:, 2:].ravel(), pred[:, 2:].ravel()])
            ax.set(xlim=limits, ylim=limits)
        for panel in axes[:, j]:
            panel.set_box_aspect(1)
            panel.yaxis.set_major_locator(MaxNLocator(3))
    axes[0, 0].set_ylabel("$q$" if planar else "$q_2$", labelpad=1)
    if planar:
        axes[1, 0].set_ylabel("$p(t)$", labelpad=2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.52, .025), columnspacing=2.4, frameon=False)
    return fig


@mpl.rc_context(_METRIC_STYLE)
def unseen_errors(runs, seeds, training_energy):
    """左图为各初值的跨种子误差，右图共用每个模型的单一能量偏移。"""
    colors, markers = ("#4472c4", "#70ad47", "#ed7d31"), ("o", "^", "s")
    planar = runs[0]["truth"].shape[-1] == 2
    fig, (ax, cal) = plt.subplots(1, 2, figsize=(460.942/72, 269.611/72))
    fig.subplots_adjust(left=.105, right=.98, bottom=.24, top=.91, wspace=.41)
    values = np.array([run["E_y"] for run in runs])
    energies = [np.ravel(training_energy)]
    x = np.arange(1, values.shape[1]+1)
    for j, (seed, run) in enumerate(zip(seeds, runs, strict=True)):
        color, marker = colors[j % 3], markers[j % 3]
        dx = (j - (len(seeds)-1)/2)*(.12 if planar else .13)
        ax.scatter(x + dx, values[j], color=color, marker=marker, label=f"Seed {seed}",
                   s=19 if planar else 24, alpha=.9 if planar else 1., linewidths=.6, zorder=4)
        true = np.ravel(run["H_reference_true"])
        aligned = np.ravel(run["H_reference_learned"]) - run["energy_offset"]
        energies.extend([true, aligned])
        cal.scatter(true, aligned, color=color, marker=marker if planar else "o",
                    s=3 if planar else 4, alpha=.18 if planar else .20,
                    linewidths=1 if planar else 0, rasterized=True, zorder=2)
    ax.vlines(x, values.min(axis=0), values.max(axis=0), color=".65" if planar else ".6",
              lw=1 if planar else .8)
    ax.scatter(x, values.mean(axis=0), color="black", marker="_", s=125 if planar else 105,
               linewidths=1.2, label="Mean", zorder=5)
    ax.set_xticks(x, [f"IC {i}" for i in x])
    ax.set(xlim=(.5, len(x)+.5), ylabel="Relative trajectory error $E_y$")
    ax.set_title("Unseen trajectories", pad=8)
    ax.grid(axis="y", ls="--", color=".86", lw=.7)
    if np.all(values > 0):
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        pad = 1. if planar else 1.35
        lo = 10.**np.floor(np.log10(values.min())) / pad
        hi = 10.**np.ceil(np.log10(values.max())) * pad
        if lo < hi:
            ax.set_ylim(lo, hi)
    limits = _limits(np.concatenate(energies), pad=.05 if planar else .065)
    cal.axvspan(np.min(training_energy), np.max(training_energy), color=".9", zorder=0)
    cal.plot(limits, limits, "k--", zorder=1 if planar else 3, lw=1.5 if planar else .85)
    cal.set(xlim=limits, ylim=limits, xlabel="Reference energy $H$",
            ylabel=r"Aligned learned energy $H_{\rm KAN}-\delta_X$")
    cal.set_title("Energy reconstruction", pad=8)
    if not planar:
        cal.xaxis.set_major_locator(MaxNLocator(4))
        cal.yaxis.set_major_locator(MaxNLocator(4))
    for panel in (ax, cal):
        panel.set_box_aspect(1)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=len(seeds)+1,
               bbox_to_anchor=(.5, .02) if planar else (.52, .025),
               columnspacing=2. if planar else 1.4, frameon=False)
    return fig
