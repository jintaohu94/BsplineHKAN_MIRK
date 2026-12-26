# BsplineHKAN_MIRK

Learn Hamiltonians from sampled trajectories with B-spline Hamiltonian Kolmogorov–Arnold networks (HKANs) and mono-implicit Runge–Kutta (MIRK) methods.

## Quick start

From the project directory, run these commands with Python 3.11.

```bash
python -m pip install -r docs/requirements.txt
python -m jupyterlab Harmonic.ipynb
```

Run the cells in order. Each notebook generates its own data and includes plots from a CPU run.

## Notebooks

| System | Hamiltonian and trajectory | Unseen initial states |
| --- | --- | --- |
| Harmonic oscillator | [Harmonic](Harmonic.ipynb) | [Harmonic_Unseen](Harmonic_Unseen.ipynb) |
| Hénon–Heiles | [Henon_Heiles](Henon_Heiles.ipynb) | [Henon_Heiles_Unseen](Henon_Heiles_Unseen.ipynb) |
| Double pendulum | [Double_pendulum](Double_pendulum.ipynb) | — |

Models train from scratch in double precision with [fixed initial spline coefficients](docs/initial_splines.npz). Set `USE_GPU = True` to use CUDA when available.

Set `COMPARE = False` to run one integrator. In Hénon–Heiles, `COMPARE_HNN` separately controls the HKAN and MLP-HNN comparison.

[Experiment settings](docs/methods.md) · [MIRK](mirk.py) · [HKAN](hkan.py) · [MLP-HNN](hnn.py) · [Citation](docs/CITATION.cff) · [MIT license](LICENSE) · [Third-party notice](docs/NOTICE-MLNN.txt)
