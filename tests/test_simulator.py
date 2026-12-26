"""测试：不需要 pytest，直接运行  python tests/test_simulator.py

5 组断言全部通过会打印 5/5 tests passed。
任何一项失败都说明环境或代码有问题，不要继续，先排查。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from qsim.gates import X, Z, H, Ry
from qsim.simulator import zero_state, apply1, cnot, probabilities
from qsim.hamiltonian import PauliTerm, term_expectation, exact_ground_energy
from qsim.vqe import vqe


def check(name, cond):
    assert cond, f"FAILED: {name}"
    print(f"  ok: {name}")


# 1. Ry(pi)|0> = |1>：绕 y 轴转 180 度，|0> 翻到 |1>
psi = apply1(zero_state(1), Ry(np.pi), 0)
check("Ry(pi)|0> = |1>", np.isclose(probabilities(psi)[1], 1.0))

# 2. H|0> = (|0>+|1>)/sqrt(2)：测量概率 50/50
psi = apply1(zero_state(1), H, 0)
check("H|0> gives 50/50", np.allclose(probabilities(psi), [0.5, 0.5]))

# 3. H X H = Z：恒等式验证（共轭变换），作用在 |0> 上仍是 |0>
psi = zero_state(1)
for U in (H, X, H):
    psi = apply1(psi, U, 0)
check("H X H = Z", np.isclose(probabilities(psi)[0], 1.0))

# 4. Bell 态：H(0) + CNOT(0->1) = (|00>+|11>)/sqrt(2)
#    验证概率分布与纠缠特征 <ZZ>=1, <XX>=1
psi = apply1(zero_state(2), H, 0)
psi = cnot(psi, 0, 1)
check("Bell state probs", np.allclose(probabilities(psi), [0.5, 0, 0, 0.5]))
zz = term_expectation(psi, PauliTerm(1.0, [(0, "Z"), (1, "Z")]))
xx = term_expectation(psi, PauliTerm(1.0, [(0, "X"), (1, "X")]))
check("Bell <ZZ>=1", np.isclose(zz, 1.0))
check("Bell <XX>=1", np.isclose(xx, 1.0))

# 5. VQE 烟测：n=4, h=1，80 轮后能量应接近精确解
#    （阈值放宽到 0.1，避免不同数值环境下的误报）
n = 4
exact = exact_ground_energy(n, 1.0, 1.0)
_, hist, _ = vqe(n, 1.0, 1.0, layers=1, iters=80, lr=0.3, seed=0)
check(
    f"VQE smoke test (vqe={hist[-1]:.4f} vs exact={exact:.4f})",
    abs(hist[-1] - exact) < 0.1,
)

print("\n5/5 tests passed.")
