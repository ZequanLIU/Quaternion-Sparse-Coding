"""
稀疏编码详细可视化
Sparse Coding Step-by-Step Visualization

这个脚本详细展示稀疏编码和字典学习的每一个步骤
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches


class DetailedSparseCoding:
    """详细的稀疏编码演示类"""

    def __init__(self, signal_dim=64, dict_size=10, sparsity=3):
        """
        初始化
        signal_dim: 信号维度 (例如8x8=64)
        dict_size: 字典大小 (原子数量)
        sparsity: 稀疏度 (非零系数个数)
        """
        self.n = signal_dim
        self.K = dict_size
        self.L = sparsity

        # 创建随机字典 (归一化)
        np.random.seed(42)
        self.dictionary = np.random.randn(self.n, self.K)
        for i in range(self.K):
            self.dictionary[:, i] /= np.linalg.norm(self.dictionary[:, i])

        # 创建真实的稀疏信号
        self.true_coef = np.zeros(self.K)
        active_atoms = np.random.choice(self.K, self.L, replace=False)
        self.true_coef[active_atoms] = np.random.randn(self.L) * 2

        # 生成观测信号 (加少量噪声)
        self.signal = self.dictionary @ self.true_coef + np.random.randn(self.n) * 0.1


def visualize_omp_algorithm():
    """可视化OMP (正交匹配追踪) 算法的每一步"""

    # 初始化
    sc = DetailedSparseCoding(signal_dim=64, dict_size=12, sparsity=3)

    # 执行OMP并记录每一步
    signal = sc.signal.copy()
    D = sc.dictionary
    L = sc.L

    # OMP初始化
    residual = signal.copy()
    selected_atoms = []
    coefficients = np.zeros(sc.K)
    residuals_history = [np.linalg.norm(residual)]

    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(4, 4, figure=fig, hspace=0.4, wspace=0.4)

    fig.suptitle('OMP算法详细步骤 - 正交匹配追踪',
                 fontsize=18, fontproperties='SimHei', fontweight='bold')

    # 步骤0: 初始状态
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(signal, 'b-', linewidth=2, label='原始信号')
    ax0.set_title('步骤0: 初始信号\n‖x‖ = {:.2f}'.format(np.linalg.norm(signal)),
                  fontsize=11, fontproperties='SimHei')
    ax0.set_xlabel('维度', fontproperties='SimHei')
    ax0.set_ylabel('值', fontproperties='SimHei')
    ax0.grid(alpha=0.3)
    ax0.legend()

    # 显示字典
    ax_dict = fig.add_subplot(gs[0, 1:3])
    dict_display = D[:, :8].T  # 显示前8个原子
    im = ax_dict.imshow(dict_display, cmap='RdBu_r', aspect='auto')
    ax_dict.set_title('字典原子 (显示前8个)', fontsize=11, fontproperties='SimHei')
    ax_dict.set_xlabel('维度', fontproperties='SimHei')
    ax_dict.set_ylabel('原子索引', fontproperties='SimHei')
    plt.colorbar(im, ax=ax_dict, fraction=0.046)

    # OMP迭代
    for step in range(L):
        # 计算所有原子与残差的内积
        correlations = np.abs(D.T @ residual)

        # 找到最大相关的原子
        best_atom = np.argmax(correlations)
        selected_atoms.append(best_atom)

        # 更新系数 (最小二乘)
        D_selected = D[:, selected_atoms]
        coefficients[selected_atoms] = np.linalg.lstsq(D_selected, signal, rcond=None)[0]

        # 更新残差
        approximation = D_selected @ coefficients[selected_atoms]
        residual = signal - approximation
        residuals_history.append(np.linalg.norm(residual))

        # 可视化这一步
        row = (step + 1) // 4 + 1
        col = (step + 1) % 4

        ax = fig.add_subplot(gs[row, col])

        # 绘制信号、近似和残差
        ax.plot(signal, 'b-', alpha=0.5, linewidth=1.5, label='原始信号')
        ax.plot(approximation, 'r--', linewidth=2, label='当前近似')
        ax.plot(residual, 'g:', linewidth=1.5, label='残差')

        ax.set_title('步骤{}: 选择原子#{}\n残差‖r‖={:.2f}'.format(
            step+1, best_atom, residuals_history[-1]),
            fontsize=10, fontproperties='SimHei')
        ax.set_xlabel('维度', fontproperties='SimHei', fontsize=9)
        ax.set_ylabel('值', fontproperties='SimHei', fontsize=9)
        ax.grid(alpha=0.3)
        if step == 0:
            ax.legend(fontsize=8)

        # 添加选中原子的标记
        info_text = '已选原子: ' + ', '.join([f'#{i}' for i in selected_atoms])
        info_text += f'\n相关度: {correlations[best_atom]:.3f}'
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
               fontsize=8, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 最终系数
    ax_coef = fig.add_subplot(gs[0, 3])
    colors = ['red' if i in selected_atoms else 'lightgray' for i in range(sc.K)]
    bars = ax_coef.bar(range(sc.K), coefficients, color=colors, alpha=0.7, edgecolor='black')
    ax_coef.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax_coef.set_title('最终稀疏系数', fontsize=11, fontproperties='SimHei')
    ax_coef.set_xlabel('原子索引', fontproperties='SimHei')
    ax_coef.set_ylabel('系数值', fontproperties='SimHei')
    ax_coef.grid(axis='y', alpha=0.3)

    # 残差下降曲线
    ax_res = fig.add_subplot(gs[3, :2])
    ax_res.plot(residuals_history, 'ro-', linewidth=2, markersize=8)
    ax_res.set_xlabel('OMP迭代步数', fontproperties='SimHei', fontsize=11)
    ax_res.set_ylabel('残差范数 ‖r‖', fontproperties='SimHei', fontsize=11)
    ax_res.set_title('残差随迭代下降', fontsize=12, fontproperties='SimHei', fontweight='bold')
    ax_res.grid(alpha=0.3)
    for i, val in enumerate(residuals_history):
        ax_res.text(i, val, f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    # 重建效果对比
    ax_compare = fig.add_subplot(gs[3, 2:])
    x_axis = np.arange(len(signal))
    width = 0.35
    ax_compare.bar(x_axis - width/2, signal, width, label='原始信号',
                   alpha=0.7, color='blue')
    ax_compare.bar(x_axis + width/2, approximation, width, label='重建信号',
                   alpha=0.7, color='red')
    ax_compare.set_xlabel('维度 (前20维)', fontproperties='SimHei', fontsize=11)
    ax_compare.set_ylabel('值', fontproperties='SimHei', fontsize=11)
    ax_compare.set_title('重建对比\n重建误差={:.4f}'.format(np.linalg.norm(signal - approximation)),
                        fontsize=12, fontproperties='SimHei', fontweight='bold')
    ax_compare.legend()
    ax_compare.grid(axis='y', alpha=0.3)
    ax_compare.set_xlim(-1, 20)  # 只显示前20维

    return fig


def visualize_dictionary_learning():
    """可视化字典学习的迭代过程"""

    np.random.seed(42)

    # 参数设置
    signal_dim = 64
    dict_size = 16
    num_signals = 50
    sparsity = 4
    num_iterations = 5

    # 生成训练数据
    # 真实字典
    true_dict = np.random.randn(signal_dim, dict_size)
    for i in range(dict_size):
        true_dict[:, i] /= np.linalg.norm(true_dict[:, i])

    # 生成稀疏信号
    signals = np.zeros((signal_dim, num_signals))
    for i in range(num_signals):
        coef = np.zeros(dict_size)
        active = np.random.choice(dict_size, sparsity, replace=False)
        coef[active] = np.random.randn(sparsity) * 2
        signals[:, i] = true_dict @ coef + np.random.randn(signal_dim) * 0.1

    # 初始化字典 (随机)
    dictionary = np.random.randn(signal_dim, dict_size)
    for i in range(dict_size):
        dictionary[:, i] /= np.linalg.norm(dictionary[:, i])

    # 记录历史
    dict_history = [dictionary.copy()]
    error_history = []

    # K-SVD迭代
    for iteration in range(num_iterations):
        # 稀疏编码阶段 (简化的OMP)
        all_coefs = np.zeros((dict_size, num_signals))
        for i in range(num_signals):
            signal = signals[:, i]
            residual = signal.copy()
            selected = []

            for _ in range(sparsity):
                correlations = np.abs(dictionary.T @ residual)
                best = np.argmax(correlations)
                selected.append(best)

                D_sel = dictionary[:, selected]
                all_coefs[selected, i] = np.linalg.lstsq(D_sel, signal, rcond=None)[0]
                residual = signal - D_sel @ all_coefs[selected, i]

        # 字典更新阶段 (简化的K-SVD)
        for atom_idx in range(dict_size):
            # 找到使用这个原子的信号
            using_signals = np.where(all_coefs[atom_idx, :] != 0)[0]

            if len(using_signals) > 0:
                # 计算误差矩阵
                E = signals[:, using_signals] - dictionary @ all_coefs[:, using_signals]
                E += np.outer(dictionary[:, atom_idx], all_coefs[atom_idx, using_signals])

                # SVD更新
                U, s, Vt = np.linalg.svd(E, full_matrices=False)
                dictionary[:, atom_idx] = U[:, 0]
                all_coefs[atom_idx, using_signals] = s[0] * Vt[0, :]

        dict_history.append(dictionary.copy())

        # 计算总误差
        reconstruction = dictionary @ all_coefs
        error = np.linalg.norm(signals - reconstruction, 'fro')
        error_history.append(error)

    # 可视化
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(3, 6, figure=fig, hspace=0.4, wspace=0.5)

    fig.suptitle('K-SVD字典学习迭代过程',
                 fontsize=18, fontproperties='SimHei', fontweight='bold')

    # 显示迭代过程中的字典
    for idx, (iter_num, D) in enumerate([(0, dict_history[0]),
                                          (1, dict_history[1]),
                                          (3, dict_history[3]),
                                          (5, dict_history[5])]):
        row = idx // 2
        col = (idx % 2) * 3

        ax = fig.add_subplot(gs[row, col:col+2])

        # 显示字典原子 (reshape为8x8的patches)
        dict_display = np.zeros((8*2, 8*8))  # 2行8列的原子
        for i in range(min(16, dict_size)):
            atom = D[:, i]
            atom_2d = atom.reshape(8, 8)
            r, c = i // 8, i % 8
            dict_display[r*8:(r+1)*8, c*8:(c+1)*8] = atom_2d

        im = ax.imshow(dict_display, cmap='RdBu_r')
        ax.set_title(f'迭代 {iter_num}: 字典原子',
                    fontsize=12, fontproperties='SimHei', fontweight='bold')
        ax.axis('off')

        if idx == 0:
            ax.text(0.5, -0.05, '(随机初始化)',
                   transform=ax.transAxes, ha='center',
                   fontsize=10, fontproperties='SimHei', style='italic')

    # 误差下降曲线
    ax_error = fig.add_subplot(gs[2, :3])
    iterations = list(range(1, len(error_history) + 1))
    ax_error.plot(iterations, error_history, 'ro-', linewidth=3, markersize=10)
    ax_error.set_xlabel('迭代次数', fontproperties='SimHei', fontsize=12)
    ax_error.set_ylabel('重建误差 ‖X - DΓ‖_F', fontproperties='SimHei', fontsize=12)
    ax_error.set_title('训练误差下降曲线', fontsize=14, fontproperties='SimHei', fontweight='bold')
    ax_error.grid(alpha=0.3)

    for i, (x, y) in enumerate(zip(iterations, error_history)):
        ax_error.text(x, y, f'{y:.1f}', ha='center', va='bottom', fontsize=10)

    # 说明文字
    ax_explain = fig.add_subplot(gs[2, 3:])
    ax_explain.axis('off')

    explanation = """
    K-SVD算法两阶段迭代:

    📍 阶段1: 稀疏编码 (固定字典D)
    • 对每个信号用OMP求稀疏系数
    • 目标: min ‖xᵢ - Dγᵢ‖² s.t. ‖γᵢ‖₀ ≤ L
    • 贪心算法,每次选最匹配的原子

    📍 阶段2: 字典更新 (固定系数Γ)
    • 逐个更新每个字典原子
    • 只考虑使用该原子的信号
    • 用SVD找到最优更新方向
    • 同时更新原子和对应系数

    ✨ 收敛性:
    • 每次迭代都减小重建误差
    • 学到的原子捕捉数据结构
    • 通常5-20次迭代收敛

    🎯 应用:
    • 图像去噪: 噪声不稀疏
    • 图像重建: 稀疏表示->重建
    • 特征提取: 学到的原子=特征
    """

    ax_explain.text(0.1, 0.5, explanation, fontsize=10, verticalalignment='center',
                   family='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))

    return fig


def visualize_qsvd_update_step():
    """详细可视化单个原子的QSVD更新步骤"""

    np.random.seed(42)

    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.4)

    fig.suptitle('K-SVD原子更新详细步骤',
                 fontsize=18, fontproperties='SimHei', fontweight='bold')

    # 模拟数据
    n, K, N = 64, 10, 20

    # 当前字典
    D = np.random.randn(n, K)
    for i in range(K):
        D[:, i] /= np.linalg.norm(D[:, i])

    # 训练信号
    X = np.random.randn(n, N)

    # 当前系数矩阵
    Gamma = np.random.randn(K, N) * 0.3
    # 设置稀疏性
    mask = np.random.rand(K, N) > 0.7
    Gamma = Gamma * mask

    # 选择要更新的原子 (例如第3个)
    k = 3

    # 步骤1: 找到使用这个原子的信号
    using_signals = np.where(Gamma[k, :] != 0)[0]
    omega_k = using_signals

    ax1 = fig.add_subplot(gs[0, 0])
    matrix_display = np.zeros((K, N))
    matrix_display[Gamma != 0] = 1
    matrix_display[k, :] = 2 * (Gamma[k, :] != 0)

    im1 = ax1.imshow(matrix_display, cmap='RdYlGn', aspect='auto')
    ax1.set_xlabel('信号索引', fontproperties='SimHei')
    ax1.set_ylabel('原子索引', fontproperties='SimHei')
    ax1.set_title('步骤1: 找到使用原子#3的信号\n(黄绿色=使用)',
                  fontsize=11, fontproperties='SimHei')
    ax1.axhline(y=k, color='red', linewidth=2, linestyle='--')

    # 步骤2: 计算误差矩阵
    E_k = X[:, omega_k].copy()
    for j in range(K):
        if j != k:
            E_k -= np.outer(D[:, j], Gamma[j, omega_k])

    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(E_k, cmap='RdBu_r', aspect='auto')
    ax2.set_xlabel('使用原子#3的信号', fontproperties='SimHei')
    ax2.set_ylabel('维度', fontproperties='SimHei')
    ax2.set_title('步骤2: 计算误差矩阵\nE_k = X - Σ(d_j·γ_j) (j≠k)',
                  fontsize=11, fontproperties='SimHei')
    plt.colorbar(im2, ax=ax2, fraction=0.046)

    # 步骤3: SVD分解
    U, s, Vt = np.linalg.svd(E_k, full_matrices=False)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(s[:min(10, len(s))], 'ro-', linewidth=2, markersize=10)
    ax3.set_xlabel('奇异值索引', fontproperties='SimHei')
    ax3.set_ylabel('奇异值大小', fontproperties='SimHei')
    ax3.set_title('步骤3: SVD分解\nE_k = UΣV^T',
                  fontsize=11, fontproperties='SimHei')
    ax3.grid(alpha=0.3)
    ax3.axvline(x=0, color='red', linewidth=2, linestyle='--',
                label=f'最大奇异值={s[0]:.2f}')
    ax3.legend()

    # 步骤4: 更新原子和系数
    d_k_new = U[:, 0]
    gamma_k_new = s[0] * Vt[0, :]

    ax4 = fig.add_subplot(gs[0, 3])
    ax4.plot(D[:, k], 'b-', linewidth=2, label='旧原子', alpha=0.6)
    ax4.plot(d_k_new, 'r-', linewidth=2, label='新原子')
    ax4.set_xlabel('维度', fontproperties='SimHei')
    ax4.set_ylabel('值', fontproperties='SimHei')
    ax4.set_title('步骤4: 更新原子\nd_k = U[:, 0]',
                  fontsize=11, fontproperties='SimHei')
    ax4.legend()
    ax4.grid(alpha=0.3)

    # 详细说明每个步骤
    ax_step1 = fig.add_subplot(gs[1, 0])
    ax_step1.axis('off')
    text1 = """
    步骤1: 识别使用该原子的信号

    • 检查系数矩阵Γ的第k行
    • 找到所有非零位置
    • 记为集合ωₖ

    本例: 原子#3被{}个信号使用
    索引: {}...
    """.format(len(omega_k), omega_k[:5] if len(omega_k) > 5 else omega_k)

    ax_step1.text(0.1, 0.5, text1, fontsize=9, verticalalignment='center',
                 family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    ax_step2 = fig.add_subplot(gs[1, 1])
    ax_step2.axis('off')
    text2 = """
    步骤2: 计算误差矩阵

    • 从信号X中减去其他原子的贡献
    • E_k = X - Σⱼ≠ₖ dⱼγⱼᵀ
    • 只保留集合ωₖ中的信号

    E_k表示: 如果移除原子k,
    剩余的重建误差

    形状: {}×{}
    """.format(E_k.shape[0], E_k.shape[1])

    ax_step2.text(0.1, 0.5, text2, fontsize=9, verticalalignment='center',
                 family='monospace', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

    ax_step3 = fig.add_subplot(gs[1, 2])
    ax_step3.axis('off')
    text3 = """
    步骤3: SVD分解

    • 对E_k进行奇异值分解
    • E_k = UΣVᵀ

    • U: 左奇异向量 (n×r)
    • Σ: 奇异值 (r×r)
    • Vᵀ: 右奇异向量 (r×|ωₖ|)

    最大奇异值σ₁给出最优更新方向
    """.format()

    ax_step3.text(0.1, 0.5, text3, fontsize=9, verticalalignment='center',
                 family='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

    ax_step4 = fig.add_subplot(gs[1, 3])
    ax_step4.axis('off')
    text4 = """
    步骤4: 更新原子和系数

    • 新原子: d_k = u₁
      (第一个左奇异向量)

    • 新系数: γₖ[ωₖ] = σ₁·v₁
      (最大奇异值×第一个右奇异向量)

    性质:
    ✓ d_k已归一化 (‖d_k‖=1)
    ✓ 最小化重建误差
    ✓ 保持字典的正交性
    """.format()

    ax_step4.text(0.1, 0.5, text4, fontsize=9, verticalalignment='center',
                 family='monospace', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.3))

    # 更新前后对比
    ax_before = fig.add_subplot(gs[2, 0:2])
    old_reconstruction = np.outer(D[:, k], Gamma[k, omega_k])
    im_before = ax_before.imshow(old_reconstruction, cmap='viridis', aspect='auto')
    ax_before.set_xlabel('信号索引', fontproperties='SimHei')
    ax_before.set_ylabel('维度', fontproperties='SimHei')
    ax_before.set_title('更新前: 原子#3的贡献\nd_k·γ_k^T',
                       fontsize=11, fontproperties='SimHei', fontweight='bold')
    plt.colorbar(im_before, ax=ax_before, fraction=0.046)

    ax_after = fig.add_subplot(gs[2, 2:])
    D_new = D.copy()
    D_new[:, k] = d_k_new
    Gamma_new = Gamma.copy()
    Gamma_new[k, omega_k] = gamma_k_new
    new_reconstruction = np.outer(D_new[:, k], Gamma_new[k, omega_k])

    im_after = ax_after.imshow(new_reconstruction, cmap='viridis', aspect='auto')
    ax_after.set_xlabel('信号索引', fontproperties='SimHei')
    ax_after.set_ylabel('维度', fontproperties='SimHei')
    ax_after.set_title('更新后: 原子#3的贡献\nd_k_new·γ_k_new^T',
                      fontsize=11, fontproperties='SimHei', fontweight='bold')
    plt.colorbar(im_after, ax=ax_after, fraction=0.046)

    # 计算误差减少
    error_before = np.linalg.norm(E_k - old_reconstruction, 'fro')
    error_after = np.linalg.norm(E_k - new_reconstruction, 'fro')

    fig.text(0.5, 0.02,
            f'更新前误差: {error_before:.2f}  →  更新后误差: {error_after:.2f}  (减少{error_before-error_after:.2f})',
            ha='center', fontsize=12, fontproperties='SimHei',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

    return fig


def visualize_complete_kqsvd_pipeline():
    """完整的K-QSVD流程图"""

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(6, 3, figure=fig, hspace=0.6, wspace=0.4)

    fig.suptitle('K-QSVD完整算法流程',
                 fontsize=20, fontproperties='SimHei', fontweight='bold')

    # 流程图的各个阶段
    stages = [
        ("输入数据", "• 训练图像patches\n• 转换为四元数表示\n• X ∈ ℍⁿˣᴺ"),
        ("初始化字典", "• 随机选择训练样本\n• 或用DCT基初始化\n• D⁽⁰⁾ ∈ ℍⁿˣᴷ"),
        ("迭代开始", "t = 1, 2, ..., T"),
        ("稀疏编码", "• 固定字典D⁽ᵗ⁻¹⁾\n• 用QOMP求每个信号的\n  稀疏表示γᵢ\n• ‖γᵢ‖₀ ≤ L"),
        ("字典更新", "• 固定系数Γ⁽ᵗ⁾\n• 逐个更新原子\n• 用QSVD更新d_k"),
        ("收敛检查", "• 误差<阈值?\n• 达到最大迭代?\n→ 是: 结束\n→ 否: t=t+1"),
        ("输出结果", "• 学到的字典D*\n• 稀疏系数Γ*\n• 可用于重建/去噪")
    ]

    colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral',
             'plum', 'peachpuff', 'lightcyan']

    positions = [
        (0, 1), (1, 1), (2, 1), (3, 0), (3, 2), (4, 1), (5, 1)
    ]

    for idx, ((stage, desc), (row, col), color) in enumerate(zip(stages, positions, colors)):
        ax = fig.add_subplot(gs[row, col])
        ax.axis('off')

        # 绘制流程框
        box_style = 'round,pad=0.5' if idx not in [2, 5] else 'round,pad=0.3'

        ax.text(0.5, 0.5, f'{stage}\n\n{desc}',
               fontsize=11 if idx in [3, 4] else 10,
               ha='center', va='center',
               bbox=dict(boxstyle=box_style, facecolor=color,
                        edgecolor='black', linewidth=2, alpha=0.7),
               fontproperties='SimHei')

        # 添加箭头
        if idx < len(stages) - 1:
            if idx == 2:  # 迭代开始,分叉到两边
                ax.annotate('', xy=(0.5, -0.3), xytext=(0.5, -0.1),
                           arrowprops=dict(arrowstyle='->', lw=2, color='black'))
            elif idx == 3:  # 稀疏编码 -> 字典更新
                next_ax = fig.add_subplot(gs[3, 2])
                # 横向箭头
            elif idx == 4:  # 字典更新 -> 收敛检查
                ax.annotate('', xy=(0.5, -0.3), xytext=(0.5, -0.1),
                           arrowprops=dict(arrowstyle='->', lw=2, color='black'))
            elif idx == 5:  # 收敛检查
                # 循环箭头
                pass
            else:
                ax.annotate('', xy=(0.5, -0.3), xytext=(0.5, -0.1),
                           arrowprops=dict(arrowstyle='->', lw=2, color='black'))

    # 添加关键公式
    ax_formula = fig.add_subplot(gs[1:3, 0])
    ax_formula.axis('off')
    formula_text = """
    核心优化问题:

    min  ‖X - DΓ‖²_F
    D,Γ

    s.t. ‖γᵢ‖₀ ≤ L, ∀i
         ‖d_k‖ = 1, ∀k

    其中:
    • X: 训练数据
    • D: 字典 (K个原子)
    • Γ: 稀疏系数矩阵
    • L: 稀疏度约束

    四元数运算:
    • 四元数乘法
    • 四元数内积
    • 四元数SVD (QSVD)
    • 四元数OMP (QOMP)
    """

    ax_formula.text(0.1, 0.5, formula_text, fontsize=10,
                   verticalalignment='center', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 添加QOMP详细步骤
    ax_qomp = fig.add_subplot(gs[4:, 0])
    ax_qomp.axis('off')
    qomp_text = """
    QOMP算法 (稀疏编码):

    输入: 信号x, 字典D, 稀疏度L
    输出: 稀疏系数γ

    1. 初始化:
       r⁽⁰⁾ = x  (残差)
       Λ⁽⁰⁾ = ∅  (选中原子集)
       γ = 0

    2. For t = 1 to L:
       a) 找最匹配原子:
          k = argmax |⟨d_j, r⁽ᵗ⁻¹⁾⟩_q|
                  j

       b) 更新原子集:
          Λ⁽ᵗ⁾ = Λ⁽ᵗ⁻¹⁾ ∪ {k}

       c) 最小二乘更新:
          γ[Λ⁽ᵗ⁾] = argmin ‖x-D[Λ⁽ᵗ⁾]γ‖²

       d) 更新残差:
          r⁽ᵗ⁾ = x - D[Λ⁽ᵗ⁾]γ[Λ⁽ᵗ⁾]

    3. 返回 γ
    """

    ax_qomp.text(0.05, 0.5, qomp_text, fontsize=9,
                verticalalignment='center', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    # 添加QSVD更新详细步骤
    ax_qsvd = fig.add_subplot(gs[4:, 2])
    ax_qsvd.axis('off')
    qsvd_text = """
    QSVD更新 (字典更新):

    For k = 1 to K: (更新第k个原子)

    1. 找使用原子k的信号:
       ωₖ = {i | γₖ[i] ≠ 0}

    2. 计算误差矩阵:
       E_k = X[ωₖ] - Σⱼ≠ₖ d_j·γⱼ[ωₖ]ᵀ

    3. 四元数SVD分解:
       E_k = U Σ Vᵀ
       (使用四元数SVD)

    4. 更新原子和系数:
       d_k ← u₁ (第一左奇异向量)
       γₖ[ωₖ] ← σ₁·v₁ᵀ

    性质:
    • 最小化 ‖E_k - d_k·γₖᵀ‖²_F
    • 保持 ‖d_k‖ = 1
    • 同时优化原子和系数
    """

    ax_qsvd.text(0.05, 0.5, qsvd_text, fontsize=9,
                verticalalignment='center', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.3))

    return fig


if __name__ == "__main__":
    print("=" * 70)
    print("详细稀疏编码和字典学习可视化")
    print("Detailed Sparse Coding and Dictionary Learning Visualization")
    print("=" * 70)

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 1. OMP算法详细步骤
    print("\n生成图1: OMP算法详细步骤...")
    fig1 = visualize_omp_algorithm()
    fig1.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/7_omp_detailed.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/7_omp_detailed.png")

    # 2. 字典学习迭代过程
    print("\n生成图2: 字典学习迭代过程...")
    fig2 = visualize_dictionary_learning()
    fig2.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/8_dict_learning.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/8_dict_learning.png")

    # 3. QSVD原子更新步骤
    print("\n生成图3: QSVD原子更新详细步骤...")
    fig3 = visualize_qsvd_update_step()
    fig3.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/9_qsvd_update.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/9_qsvd_update.png")

    # 4. 完整K-QSVD流程图
    print("\n生成图4: K-QSVD完整流程图...")
    fig4 = visualize_complete_kqsvd_pipeline()
    fig4.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/10_kqsvd_pipeline.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/10_kqsvd_pipeline.png")

    print("\n" + "=" * 70)
    print("所有详细可视化已生成!")
    print("=" * 70)

    print("\n生成的可视化图像:")
    print("  7_omp_detailed.png      - OMP算法每一步的详细过程")
    print("  8_dict_learning.png     - 字典学习的迭代过程")
    print("  9_qsvd_update.png       - 单个原子的SVD更新步骤")
    print("  10_kqsvd_pipeline.png   - K-QSVD算法完整流程图")

    plt.show()
