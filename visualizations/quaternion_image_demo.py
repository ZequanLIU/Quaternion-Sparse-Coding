"""
四元数图像处理演示
Quaternion Image Processing Demo

演示如何使用四元数表示和处理彩色图像
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


class QuaternionImage:
    """四元数图像类"""
    def __init__(self, rgb_image):
        """
        从RGB图像创建四元数图像
        rgb_image: shape (H, W, 3) 的numpy数组, 值范围 [0, 255]

        四元数表示: q = 0 + (R/255)i + (G/255)j + (B/255)k
        """
        if rgb_image.max() > 1.0:
            rgb_image = rgb_image / 255.0

        H, W, _ = rgb_image.shape
        self.data = np.zeros((H, W, 4))
        self.data[:, :, 0] = 0  # 实部 = 0
        self.data[:, :, 1] = rgb_image[:, :, 0]  # i = R
        self.data[:, :, 2] = rgb_image[:, :, 1]  # j = G
        self.data[:, :, 3] = rgb_image[:, :, 2]  # k = B

    def to_rgb(self):
        """转换回RGB图像"""
        return self.data[:, :, 1:]

    def magnitude(self):
        """计算每个像素的四元数模长"""
        return np.sqrt(np.sum(self.data**2, axis=2))

    def get_channel(self, channel):
        """获取指定通道 (0=real, 1=i/R, 2=j/G, 3=k/B)"""
        return self.data[:, :, channel]


def create_demo_image():
    """创建一个演示用的彩色图像"""
    size = 100
    img = np.zeros((size, size, 3))

    # 创建渐变色块
    for i in range(size):
        for j in range(size):
            # 红色渐变
            if i < size // 3:
                img[i, j] = [255, j * 255 / size, 0]
            # 绿色渐变
            elif i < 2 * size // 3:
                img[i, j] = [j * 255 / size, 255, i * 255 / size]
            # 蓝色渐变
            else:
                img[i, j] = [0, (size - j) * 255 / size, 255]

    return img.astype(np.uint8)


def visualize_quaternion_decomposition():
    """可视化四元数图像的分解"""
    # 创建演示图像
    rgb_img = create_demo_image()
    q_img = QuaternionImage(rgb_img)

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)

    # 原始RGB图像
    ax_rgb = fig.add_subplot(gs[0, :2])
    ax_rgb.imshow(rgb_img)
    ax_rgb.set_title('原始RGB图像', fontsize=16, fontproperties='SimHei', fontweight='bold')
    ax_rgb.axis('off')

    # 四元数表示说明
    ax_explain = fig.add_subplot(gs[0, 2:])
    ax_explain.axis('off')
    explain_text = """
    四元数图像表示:

    每个像素表示为一个四元数:
    q = a + bi + cj + dk

    其中:
    • a (实部) = 0
    • b (i分量) = R/255 (红色通道)
    • c (j分量) = G/255 (绿色通道)
    • d (k分量) = B/255 (蓝色通道)

    优势:
    ✓ 将RGB三个通道作为整体处理
    ✓ 保持颜色通道间的相关性
    ✓ 可以使用四元数代数运算
    """
    ax_explain.text(0.1, 0.5, explain_text, fontsize=12, verticalalignment='center',
                   family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    # 四个分量的可视化
    components = ['实部 (a)', 'i分量 (R)', 'j分量 (G)', 'k分量 (B)']
    cmaps = ['gray', 'Reds', 'Greens', 'Blues']

    for idx in range(4):
        ax = fig.add_subplot(gs[1, idx])
        channel_data = q_img.get_channel(idx)
        im = ax.imshow(channel_data, cmap=cmaps[idx])
        ax.set_title(components[idx], fontsize=12, fontproperties='SimHei')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 四元数模长
    ax_mag = fig.add_subplot(gs[2, 0])
    magnitude = q_img.magnitude()
    im = ax_mag.imshow(magnitude, cmap='viridis')
    ax_mag.set_title('四元数模长\n|q| = √(a²+b²+c²+d²)', fontsize=12, fontproperties='SimHei')
    ax_mag.axis('off')
    plt.colorbar(im, ax=ax_mag, fraction=0.046, pad=0.04)

    # R通道
    ax_r = fig.add_subplot(gs[2, 1])
    ax_r.imshow(rgb_img[:, :, 0], cmap='Reds')
    ax_r.set_title('仅R通道', fontsize=12, fontproperties='SimHei')
    ax_r.axis('off')

    # G通道
    ax_g = fig.add_subplot(gs[2, 2])
    ax_g.imshow(rgb_img[:, :, 1], cmap='Greens')
    ax_g.set_title('仅G通道', fontsize=12, fontproperties='SimHei')
    ax_g.axis('off')

    # B通道
    ax_b = fig.add_subplot(gs[2, 3])
    ax_b.imshow(rgb_img[:, :, 2], cmap='Blues')
    ax_b.set_title('仅B通道', fontsize=12, fontproperties='SimHei')
    ax_b.axis('off')

    return fig


def visualize_image_patches():
    """可视化图像块的四元数表示 (对应项目中的patch操作)"""
    # 创建一个简单的彩色图像
    rgb_img = create_demo_image()
    q_img = QuaternionImage(rgb_img)

    # 提取一个8x8的patch (对应项目中的patch_size = 8)
    patch_size = 8
    start_row, start_col = 10, 10
    patch_rgb = rgb_img[start_row:start_row+patch_size, start_col:start_col+patch_size]
    patch_q = q_img.data[start_row:start_row+patch_size, start_col:start_col+patch_size]

    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(2, 5, figure=fig, hspace=0.3, wspace=0.4)

    # 完整图像
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb_img)
    ax1.add_patch(plt.Rectangle((start_col, start_row), patch_size, patch_size,
                                fill=False, edgecolor='red', linewidth=3))
    ax1.set_title('完整图像\n(红框为提取的patch)', fontsize=12, fontproperties='SimHei')
    ax1.axis('off')

    # 提取的patch
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(patch_rgb)
    ax2.set_title(f'提取的 {patch_size}×{patch_size} Patch', fontsize=12, fontproperties='SimHei')
    ax2.axis('off')

    # Patch的四元数表示说明
    ax3 = fig.add_subplot(gs[0, 2:])
    ax3.axis('off')
    explanation = f"""
    图像块(Patch)的四元数表示:

    1. 提取 {patch_size}×{patch_size} 的图像块

    2. 转换为四元数矩阵:
       • 形状: ({patch_size}, {patch_size}, 4)
       • 第1层: 实部 (全0)
       • 第2层: R通道
       • 第3层: G通道
       • 第4层: B通道

    3. 向量化为列向量:
       • 展平每个通道: {patch_size}×{patch_size} = {patch_size*patch_size} 个像素
       • 四元数向量长度: {patch_size*patch_size}

    这样可以用四元数稀疏编码算法处理!
    """
    ax3.text(0.05, 0.5, explanation, fontsize=11, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))

    # Patch的各个分量
    components = ['实部', 'R通道(i)', 'G通道(j)', 'B通道(k)']
    cmaps = ['gray', 'Reds', 'Greens', 'Blues']

    for idx in range(4):
        ax = fig.add_subplot(gs[1, idx])
        im = ax.imshow(patch_q[:, :, idx], cmap=cmaps[idx])
        ax.set_title(components[idx], fontsize=11, fontproperties='SimHei')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 向量化表示
    ax_vec = fig.add_subplot(gs[1, 4])
    # 将patch展平为向量
    patch_flat = patch_q.reshape(-1, 4)
    # 显示前20个四元数的模长
    magnitudes = np.sqrt(np.sum(patch_flat[:20]**2, axis=1))
    ax_vec.bar(range(20), magnitudes, color='teal', alpha=0.7)
    ax_vec.set_xlabel('像素索引', fontsize=10, fontproperties='SimHei')
    ax_vec.set_ylabel('四元数模长', fontsize=10, fontproperties='SimHei')
    ax_vec.set_title(f'向量化后的四元数\n(前20个像素)', fontsize=11, fontproperties='SimHei')
    ax_vec.grid(axis='y', alpha=0.3)

    return fig


def visualize_sparse_coding_concept():
    """可视化稀疏编码的概念"""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)

    # 标题
    fig.suptitle('四元数稀疏编码 (K-QSVD) 概念', fontsize=18, fontproperties='SimHei', fontweight='bold')

    # 1. 输入patch
    ax1 = fig.add_subplot(gs[0, 0])
    demo_patch = create_demo_image()[20:28, 20:28]
    ax1.imshow(demo_patch)
    ax1.set_title('① 输入图像块\n(8×8 像素)', fontsize=12, fontproperties='SimHei')
    ax1.axis('off')

    # 2. 四元数表示
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    ax2.text(0.5, 0.5, '→\n转换为\n四元数\n向量\n\nX ∈ ℍ⁶⁴',
            fontsize=14, ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))
    ax2.set_title('② 四元数表示', fontsize=12, fontproperties='SimHei')

    # 3. 字典原子
    ax3 = fig.add_subplot(gs[0, 2])
    dict_size = 8
    np.random.seed(42)
    atoms = np.random.rand(8, 8, 3)
    atoms_grid = np.zeros((8, 8*dict_size, 3))
    for i in range(dict_size):
        atoms_grid[:, i*8:(i+1)*8] = np.random.rand(8, 8, 3)
    ax3.imshow(atoms_grid)
    ax3.set_title(f'③ 字典原子\n(D ∈ ℍ⁶⁴ˣ¹²⁶)', fontsize=12, fontproperties='SimHei')
    ax3.axis('off')

    # 4. 稀疏表示公式
    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis('off')
    formula = """
    稀疏编码目标:

        min  ‖X - DΓ‖²_F    subject to  ‖γᵢ‖₀ ≤ L
         D,Γ

    其中:
    • X: 输入的四元数patch向量 (大小: 64×N, N是patch数量)
    • D: 四元数字典 (大小: 64×126, 126个原子)
    • Γ: 稀疏系数矩阵 (大小: 126×N)
    • L: 稀疏度 (例如 L=5, 每个patch只用5个原子表示)
    • ‖·‖₀: L0范数 (非零元素个数)

    K-QSVD算法交替优化:
    1. 固定字典D, 用四元数OMP(QOMP)求解稀疏系数Γ
    2. 固定Γ, 用四元数SVD(QSVD)更新字典D
    """
    ax4.text(0.5, 0.5, formula, fontsize=12, ha='center', va='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    # 5. 稀疏系数
    ax5 = fig.add_subplot(gs[2, 0])
    sparse_coef = np.zeros(20)
    sparse_coef[[2, 5, 9, 13, 17]] = [0.8, -0.5, 0.6, 0.9, -0.4]  # 只有5个非零
    colors = ['red' if c != 0 else 'lightgray' for c in sparse_coef]
    ax5.bar(range(20), sparse_coef, color=colors, alpha=0.7, edgecolor='black')
    ax5.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax5.set_xlabel('字典原子索引', fontsize=10, fontproperties='SimHei')
    ax5.set_ylabel('系数值', fontsize=10, fontproperties='SimHei')
    ax5.set_title('④ 稀疏系数\n(L=5, 只有5个非零)', fontsize=12, fontproperties='SimHei')
    ax5.grid(axis='y', alpha=0.3)

    # 6. 重建过程
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    ax6.text(0.5, 0.5, 'X̂ = D × Γ\n\n重建的\n四元数向量',
            fontsize=14, ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.3))
    ax6.set_title('⑤ 重建', fontsize=12, fontproperties='SimHei')

    # 7. 重建图像
    ax7 = fig.add_subplot(gs[2, 2])
    reconstructed = demo_patch  # 演示用,实际应该是重建结果
    ax7.imshow(reconstructed)
    ax7.set_title('⑥ 重建图像块', fontsize=12, fontproperties='SimHei')
    ax7.axis('off')

    return fig


if __name__ == "__main__":
    print("=" * 60)
    print("四元数图像处理可视化")
    print("Quaternion Image Processing Visualization")
    print("=" * 60)

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 四元数图像分解
    print("\n生成图1: 四元数图像分解...")
    fig1 = visualize_quaternion_decomposition()
    fig1.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/4_quaternion_image_decomposition.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/4_quaternion_image_decomposition.png")

    # 2. 图像块的四元数表示
    print("\n生成图2: 图像块的四元数表示...")
    fig2 = visualize_image_patches()
    fig2.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/5_quaternion_patches.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/5_quaternion_patches.png")

    # 3. 稀疏编码概念
    print("\n生成图3: 四元数稀疏编码概念...")
    fig3 = visualize_sparse_coding_concept()
    fig3.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/6_sparse_coding_concept.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/6_sparse_coding_concept.png")

    print("\n" + "=" * 60)
    print("所有图像处理可视化已生成!")
    print("=" * 60)

    # 演示一些统计信息
    print("\n【图像的四元数统计】")
    demo_img = create_demo_image()
    q_img = QuaternionImage(demo_img)

    print(f"图像大小: {demo_img.shape[0]} × {demo_img.shape[1]}")
    print(f"四元数数据形状: {q_img.data.shape}")
    print(f"平均四元数模长: {q_img.magnitude().mean():.4f}")
    print(f"最大四元数模长: {q_img.magnitude().max():.4f}")
    print(f"最小四元数模长: {q_img.magnitude().min():.4f}")

    # patch统计
    patch_size = 8
    total_pixels = demo_img.shape[0] * demo_img.shape[1]
    num_patches = (total_pixels // (patch_size ** 2))
    print(f"\n如果分成 {patch_size}×{patch_size} 的patches:")
    print(f"大约可以提取: {num_patches} 个patches")
    print(f"每个patch的四元数向量长度: {patch_size * patch_size}")

    plt.show()
