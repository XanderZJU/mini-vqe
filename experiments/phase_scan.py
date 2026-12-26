"""实验二：扫描横向磁场 h，用量子近似手段观察量子相变。

对每个 h 跑 VQE，并采用"热启动"（以上一个 h 收敛的参数作初值）加速。
画两张图：
1. 基态能量 E0 vs h：VQE 数据点 vs 精确对角化曲线 → 验证算法正确性
2. x 方向磁化强度 m_x vs h：h→0 铁磁相（m_x→0），h→∞ 顺磁相（m_x→1）
   热力学极限下相变点在 h = J = 1；有限尺寸（n=6）表现为快速 crossover

运行（在项目根目录）：
    python experiments/phase_scan.py
输出：
    results/phase_diagram.png
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qsim.hamiltonian import exact_ground_energy, magnetization_x
from qsim.vqe import vqe, ansatz

N, J, LAYERS, ITERS = 6, 1.0, 2, 200
h_values = np.linspace(0.0, 2.2, 12)

e_vqe, mx_vqe = [], []
params = None  # 第一个 h 随机初始化，之后热启动
for h in h_values:
    params, history, _ = vqe(
        N, J, h, layers=LAYERS, iters=ITERS, lr=0.3, seed=42, init=params
    )
    psi = ansatz(params, N, LAYERS)
    e_vqe.append(history[-1])
    mx_vqe.append(magnetization_x(psi, N))
    print(f"h={h:.2f}  E0(vqe)={history[-1]:+.4f}  m_x={mx_vqe[-1]:.3f}")

# 精确解画成光滑曲线作对照
h_dense = np.linspace(0, 2.2, 45)
e_exact = [exact_ground_energy(N, J, h) for h in h_dense]

os.makedirs("results", exist_ok=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.plot(h_dense, e_exact, "-", label="exact diagonalization")
ax1.plot(h_values, e_vqe, "o", label="VQE")
ax1.set_xlabel("transverse field h")
ax1.set_ylabel("ground state energy E0")
ax1.set_title(f"TFIM ground energy (n={N})")
ax1.legend()

ax2.plot(h_values, mx_vqe, "s-", color="darkorange", label="VQE")
ax2.axvline(1.0, color="gray", ls="--", label="critical point h=1 (thermodynamic limit)")
ax2.set_xlabel("transverse field h")
ax2.set_ylabel("m_x = <X>")
ax2.set_title(f"transverse magnetization (n={N})")
ax2.legend()

fig.tight_layout()
fig.savefig("results/phase_diagram.png", dpi=150)
print("saved -> results/phase_diagram.png")
