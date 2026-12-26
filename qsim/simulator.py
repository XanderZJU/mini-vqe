"""态向量模拟器核心。

关键约定（面试高频问题）：
- n 个量子比特的态用长度为 2**n 的复数数组 psi 表示（态向量 / statevector）
- 下标 i 的二进制第 q 位 = 第 q 号比特的取值
  （小端约定：0 号比特是最低有效位，i = sum(b_q * 2**q)）
- 态向量随比特数指数增长（2**n），这正是经典计算机模拟量子系统的根本困难

单比特门的作用方式：
把"第 q 位为 0"的振幅和"第 q 位为 1"的振幅两两配对，
每一对乘以 2x2 门矩阵。这等价于算符 I ⊗ ... ⊗ U ⊗ ... ⊗ I 作用在态上，
但完全避开了构造 2**n x 2**n 大矩阵。
"""
import numpy as np


def zero_state(n):
    """制备 |00...0> 态。"""
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = 1.0
    return psi


def apply1(psi, U, q):
    """把单比特门 U 作用到第 q 号比特上，返回新的态向量。

    实现：step = 2**q。下标第 q 位为 0 的位置 i0 与其配对位置 i1 = i0 | step
    构成一个 2 维子空间，在这个子空间里做矩阵乘法即可。
    """
    step = 1 << q
    idx = np.arange(psi.shape[0])
    i0 = idx[(idx & step) == 0]  # 第 q 位为 0 的所有下标
    i1 = i0 | step               # 对应的第 q 位为 1 的下标
    a, b = psi[i0], psi[i1]
    out = psi.copy()
    out[i0] = U[0, 0] * a + U[0, 1] * b
    out[i1] = U[1, 0] * a + U[1, 1] * b
    return out


def cnot(psi, control, target):
    """受控非门：控制位为 1 时翻转目标位（交换成对的振幅）。"""
    idx = np.arange(psi.shape[0])
    mask = ((idx >> control) & 1 == 1) & ((idx >> target) & 1 == 0)
    src = idx[mask]
    dst = src | (1 << target)
    out = psi.copy()
    out[dst] = psi[src]
    out[src] = psi[dst]
    return out


def probabilities(psi):
    """测量概率分布：|振幅|^2（玻恩规则）。"""
    return np.abs(psi) ** 2


def sample(psi, shots=1000, seed=None):
    """按玻恩规则采样测量结果，返回长度为 shots 的基态下标数组。"""
    rng = np.random.default_rng(seed)
    return rng.choice(psi.shape[0], size=shots, p=probabilities(psi))
