# mini-vqe

从零实现的量子线路模拟器 + 变分量子本征求解器（VQE），求解横场伊辛模型（TFIM）基态并观察量子相变。

**纯 NumPy 实现，不依赖 Qiskit / PennyLane 等任何现成量子计算框架**——每一个门操作、每一次期望值计算都是显式的线性代数，目标是彻底理解而非调包。

## 结果

**VQE 收敛性**（n=6 比特, h=1.0, 2 层拟设, 300 轮 Adam）：
最终能量 -7.2860 vs 精确对角化 -7.2962，**相对误差 0.14%**

![convergence](results/convergence.png)

**量子相变扫描**：扫描横向磁场 h ∈ [0, 2.2]，VQE 数据点与精确对角化曲线一致；
磁化强度 m_x 在 h=1（热力学极限相变点）附近呈现清晰的 crossover。

![phase diagram](results/phase_diagram.png)

## 物理背景

横场伊辛模型：

```
H = -J Σ Z_i Z_{i+1} - h Σ X_i
```

- 第一项：相邻自旋同向能量更低 → 铁磁序（经典）
- 第二项：横向磁场诱导自旋翻转 → 量子涨落
- 两者竞争，热力学极限下 h = J 处发生**量子相变**（零温相变，由量子涨落而非热涨落驱动）
- 有限尺寸下相变点表现为快速 crossover，n=6 即可定性观察

## 方法

| 组件 | 实现 |
|---|---|
| 态向量模拟器 | 长度 2^n 复数数组，小端约定；单比特门 = 振幅两两配对做 2×2 矩阵乘，避免构造 2^n×2^n 矩阵 |
| 期望值计算 | ⟨ψ\|P\|ψ⟩：泡利串逐项作用后与原态内积 |
| 拟设 (ansatz) | 硬件高效拟设：每层 = 逐比特 Ry、Rz 旋转 + CNOT 纠缠链 |
| 梯度 | 参数位移法：dE/dθ = [E(θ+π/2) − E(θ−π/2)] / 2（对旋转门精确成立，真实量子硬件上同样可用） |
| 优化器 | 手写 Adam |
| 验证 | 与精确对角化（`np.linalg.eigvalsh`）对比 + 5 组单元测试 |

## 项目结构

```
mini-vqe/
├── qsim/
│   ├── gates.py        # 单比特门与旋转门（2x2 矩阵）
│   ├── simulator.py    # 态向量模拟器：门作用、CNOT、测量采样
│   ├── hamiltonian.py  # TFIM 哈密顿量、期望值、精确对角化
│   └── vqe.py          # 拟设、参数位移梯度、Adam、VQE 主循环
├── experiments/
│   ├── run_vqe.py      # 实验一：固定 h 的收敛曲线
│   └── phase_scan.py   # 实验二：扫描 h 观察量子相变（热启动加速）
├── tests/
│   └── test_simulator.py  # 5 组断言（Bell 态、门恒等式、VQE 烟测）
└── results/            # 运行实验后生成的图
```

## 快速开始

```bash
pip install -r requirements.txt
python tests/test_simulator.py      # 先跑测试，5/5 通过再继续
python experiments/run_vqe.py       # 生成 results/convergence.png
python experiments/phase_scan.py    # 生成 results/phase_diagram.png
```

## 局限与扩展方向

- 态向量模拟内存随比特数指数增长（2^n），n > 20 不可行——这正是量子计算难以被经典模拟的原因
- 未含噪声模型；可扩展方向：密度矩阵/蒙特卡洛波函数法模拟噪声、Trotter 化时间演化、更大拟设表达力分析（barren plateau 现象）

## 开发方式

本项目在 AI 结对编程（Claude）辅助下完成：物理方案设计、正确性验证标准（与精确对角化对比、单元测试）由作者制定，代码经作者逐行审阅并理解。这本身就是本项目想展示的能力之一——用 AI 工具高效完成有技术深度的工程任务。
