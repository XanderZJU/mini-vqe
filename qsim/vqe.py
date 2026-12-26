"""VQE：变分量子本征求解器（Variational Quantum Eigensolver）。

核心思想 —— 变分原理：
    对任意归一化试探态 |psi(theta)>，都有 <psi(theta)|H|psi(theta)> >= E0
所以用含参量子线路制备试探态，用经典优化器不断调 theta 使能量下降，
就能逼近基态能量。这是 NISQ 时代最重要的量子算法之一。

三个组成部分：
1. 拟设（ansatz）：每层 = 每个比特作用 Ry、Rz 旋转，再接 CNOT 链制造纠缠。
   "硬件高效拟设"——门少、易在真实量子芯片上跑。
2. 梯度：参数位移法（parameter-shift rule）。
   对 R_u(theta) = exp(-i theta u / 2) 形式的旋转门，可以严格证明
       dE/dtheta = [E(theta + pi/2) - E(theta - pi/2)] / 2
   好处：在真实量子计算机上也能用（只需跑两次线路），且不是数值微分而是精确梯度。
3. 优化器：手写 Adam（带动量 + 自适应学习率的梯度下降，深度学习标配）。
"""
import numpy as np

from .gates import Ry, Rz
from .simulator import zero_state, apply1, cnot
from .hamiltonian import transverse_ising, energy


def num_params(n, layers):
    """参数总数：每层每个比特 2 个（Ry、Rz 各一个），共 layers+1 个旋转块。"""
    return 2 * n * (layers + 1)


def ansatz(params, n, layers):
    """按参数生成试探态。参数排列顺序：逐层 → 逐比特 → (Ry, Rz)。"""
    psi = zero_state(n)
    p = 0
    for block in range(layers + 1):
        for q in range(n):
            psi = apply1(psi, Ry(params[p]), q)
            p += 1
            psi = apply1(psi, Rz(params[p]), q)
            p += 1
        if block < layers:  # 旋转块之间插入纠缠层
            for q in range(n - 1):
                psi = cnot(psi, q, q + 1)
    return psi


def vqe_energy(params, n, layers, terms):
    """给定参数，返回试探态的能量期望值。"""
    return energy(ansatz(params, n, layers), terms)


def parameter_shift_gradient(params, n, layers, terms):
    """参数位移法求梯度（对每个参数各跑两次线路）。"""
    g = np.zeros_like(params)
    for k in range(len(params)):
        old = params[k]
        params[k] = old + np.pi / 2
        e_plus = vqe_energy(params, n, layers, terms)
        params[k] = old - np.pi / 2
        e_minus = vqe_energy(params, n, layers, terms)
        params[k] = old
        g[k] = (e_plus - e_minus) / 2
    return g


def vqe(n, J=1.0, h=1.0, layers=2, iters=300, lr=0.3, seed=42, init=None, verbose=False):
    """跑一轮完整的 VQE，返回 (最优参数, 能量历史, 哈密顿量项)。

    init：可以传入已有参数做"热启动"（扫描 h 时大幅加速）。
    """
    terms = transverse_ising(n, J, h)
    rng = np.random.default_rng(seed)
    if init is None:
        params = rng.uniform(-0.1, 0.1, size=num_params(n, layers))
    else:
        params = init.copy()

    m = np.zeros_like(params)  # 一阶动量
    v = np.zeros_like(params)  # 二阶动量
    history = []

    for t in range(1, iters + 1):
        g = parameter_shift_gradient(params, n, layers, terms)
        # Adam 更新
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        params -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        e = vqe_energy(params, n, layers, terms)
        history.append(e)
        if verbose and t % 50 == 0:
            print(f"  iter {t:4d}  E = {e:.6f}")

    return params, np.array(history), terms
