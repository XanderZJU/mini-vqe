"""实验一：固定磁场强度 h，跑 VQE，画能量收敛曲线并与精确解对比。

运行（在项目根目录）：
    python experiments/run_vqe.py
输出：
    results/convergence.png
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib

matplotlib.use("Agg")  # 无界面模式，直接存图；想弹窗看图可删掉这行
import matplotlib.pyplot as plt

from qsim.hamiltonian import exact_ground_energy
from qsim.vqe import vqe

N, J, H_FIELD, LAYERS, ITERS = 6, 1.0, 1.0, 2, 300

exact = exact_ground_energy(N, J, H_FIELD)
print(f"system: n={N} qubits, J={J}, h={H_FIELD}, layers={LAYERS}")
print(f"exact ground energy (diagonalization): {exact:.6f}")

params, history, _ = vqe(
    N, J, H_FIELD, layers=LAYERS, iters=ITERS, lr=0.3, seed=42, verbose=True
)

final = history[-1]
err = abs(final - exact) / abs(exact)
print(f"VQE final energy: {final:.6f}   relative error: {err:.3%}")

os.makedirs("results", exist_ok=True)
plt.figure(figsize=(7, 4.5))
plt.plot(history, label="VQE energy")
plt.axhline(exact, color="r", ls="--", label=f"exact: {exact:.4f}")
plt.xlabel("iteration")
plt.ylabel("energy")
plt.title(f"VQE on TFIM (n={N}, h={H_FIELD}) - rel. err {err:.2%}")
plt.legend()
plt.tight_layout()
plt.savefig("results/convergence.png", dpi=150)
print("saved -> results/convergence.png")
