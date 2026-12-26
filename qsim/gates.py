"""单比特量子门。

约定：
- 所有门都是 2x2 复数矩阵（numpy.ndarray, dtype=complex）
- 旋转门定义为 R_u(theta) = exp(-i * theta * u / 2)，u ∈ {x, y, z}
  这个形式保证了"参数位移"（parameter-shift）梯度公式精确成立：
  dE/dtheta = [E(theta + pi/2) - E(theta - pi/2)] / 2
"""
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def Rx(theta):
    """绕 x 轴旋转 theta 角。"""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def Ry(theta):
    """绕 y 轴旋转 theta 角（实矩阵，最容易直观理解）。"""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def Rz(theta):
    """绕 z 轴旋转 theta 角（只改变两个基态的相对相位）。"""
    return np.array(
        [[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex
    )
