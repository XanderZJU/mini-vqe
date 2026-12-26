"""哈密顿量与期望值计算。

目标体系：横场伊辛模型（Transverse-Field Ising Model, TFIM）

    H = -J * sum(Z_i Z_{i+1})  -  h * sum(X_i)

物理图像：
- 第一项（J>0）：相邻自旋同向排列能量更低 → 铁磁倾向（经典序）
- 第二项（h>0）：横向磁场把自旋拉向 x 方向 → 量子涨落（量子无序）
- 两者竞争，在热力学极限下 h = J 处发生量子相变：
  h < J 铁磁相（m_x ≈ 0），h > J 顺磁相（m_x ≈ 1）
- 有限尺寸下相变点表现为快速的 crossover，本项目 n=6 也能清楚看到

期望值 <psi|P|psi> 的计算：
把泡利串 P 逐个作用到态上得到 |phi> = P|psi>，再做内积 <psi|phi>。
np.vdot(a, b) = sum(conj(a) * b)，正好是 <psi|phi>。
"""
import numpy as np

from .gates import X, Z, I2
from .simulator import apply1

PAULI = {"X": X, "Z": Z}


class PauliTerm:
    """一个泡利串项：coeff * P_{q0} P_{q1} ...，例如 -J * Z_2 Z_3。"""

    def __init__(self, coeff, ops):
        self.coeff = coeff
        self.ops = ops  # 形如 [(qubit_index, "X"/"Z"), ...]

    def __repr__(self):
        s = " ".join(f"{p}_{q}" for q, p in self.ops)
        return f"({self.coeff:+.3f}) * {s}"


def term_expectation(psi, term):
    """计算 <psi|P|psi>（取实部，物理可观测量必为实数）。"""
    phi = psi
    for q, p in term.ops:
        phi = apply1(phi, PAULI[p], q)
    return term.coeff * np.vdot(psi, phi).real


def energy(psi, terms):
    """总能量 = 所有泡利串项的期望值之和。"""
    return sum(term_expectation(psi, t) for t in terms)


def transverse_ising(n, J=1.0, h=1.0):
    """构造 n 比特开边界 TFIM 的哈密顿量（泡利串列表）。"""
    terms = [PauliTerm(-J, [(i, "Z"), (i + 1, "Z")]) for i in range(n - 1)]
    terms += [PauliTerm(-h, [(i, "X")]) for i in range(n)]
    return terms


def magnetization_x(psi, n):
    """x 方向平均磁化强度 m_x = (1/n) * sum(<X_i>)，量子相变的序参量。"""
    return float(np.mean([term_expectation(psi, PauliTerm(1.0, [(i, "X")])) for i in range(n)]))


# ---------- 精确对角化：小体系的金标准，用来验证 VQE 结果 ----------


def _embed(n, ops):
    """把作用在个别比特上的算符通过克罗内克积嵌入到 2**n 维全空间。

    注意与模拟器的小端约定一致：kron 从第 n-1 号比特乘到第 0 号比特，
    使最左侧因子对应最高有效位。
    """
    mats = [I2] * n
    for q, M in ops:
        mats[q] = M
    out = mats[n - 1]
    for k in range(n - 2, -1, -1):
        out = np.kron(out, mats[k])
    return out


def exact_ground_energy(n, J=1.0, h=1.0):
    """精确对角化求基态能量（仅适用于小体系，n<=10 很轻松）。"""
    dim = 1 << n
    Hm = np.zeros((dim, dim), dtype=complex)
    for i in range(n - 1):
        Hm += -J * _embed(n, [(i, Z), (i + 1, Z)])
    for i in range(n):
        Hm += -h * _embed(n, [(i, X)])
    return float(np.linalg.eigvalsh(Hm)[0].real)
