"""
四元数基础概念可视化
Quaternion Basics Visualization

这个脚本帮助初学者理解四元数的基本概念和运算
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d.proj3d import proj_transform

class Arrow3D(FancyArrowPatch):
    """3D箭头绘制工具"""
    def __init__(self, x, y, z, dx, dy, dz, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._xyz = (x, y, z)
        self._dxdydz = (dx, dy, dz)

    def do_3d_projection(self, renderer=None):
        x1, y1, z1 = self._xyz
        dx, dy, dz = self._dxdydz
        x2, y2, z2 = (x1 + dx, y1 + dy, z1 + dz)

        xs, ys, zs = proj_transform((x1, x2), (y1, y2), (z1, z2), self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


class Quaternion:
    """四元数类"""
    def __init__(self, a, b, c, d):
        """
        初始化四元数 q = a + bi + cj + dk
        a: 实部 (real part)
        b, c, d: 虚部 (imaginary parts)
        """
        self.a = a  # 实部
        self.b = b  # i 分量
        self.c = c  # j 分量
        self.d = d  # k 分量

    def __repr__(self):
        return f"{self.a:.2f} + {self.b:.2f}i + {self.c:.2f}j + {self.d:.2f}k"

    def __mul__(self, other):
        """四元数乘法 (对应Qmult.m)"""
        a1, b1, c1, d1 = self.a, self.b, self.c, self.d
        a2, b2, c2, d2 = other.a, other.b, other.c, other.d

        # 根据Qmult.m中的公式
        a = a1*a2 - b1*b2 - c1*c2 - d1*d2
        b = a1*b2 + b1*a2 + c1*d2 - d1*c2
        c = a1*c2 + c1*a2 + d1*b2 - b1*d2
        d = a1*d2 + d1*a2 + b1*c2 - c1*b2

        return Quaternion(a, b, c, d)

    def abs(self):
        """四元数模长 (对应Q_abs.m)"""
        return np.sqrt(self.a**2 + self.b**2 + self.c**2 + self.d**2)

    def conjugate(self):
        """四元数共轭"""
        return Quaternion(self.a, -self.b, -self.c, -self.d)

    def to_vector(self):
        """转换为向量形式"""
        return np.array([self.a, self.b, self.c, self.d])


def visualize_quaternion_structure():
    """可视化四元数的结构"""
    fig = plt.figure(figsize=(15, 5))

    # 子图1: 四元数的4个分量
    ax1 = fig.add_subplot(131)
    q = Quaternion(1, 2, 3, 4)
    components = ['a\n(实部)', 'bi\n(虚部i)', 'cj\n(虚部j)', 'dk\n(虚部k)']
    values = [q.a, q.b, q.c, q.d]
    colors = ['red', 'blue', 'green', 'orange']

    bars = ax1.bar(components, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax1.set_ylabel('数值', fontsize=12, fontproperties='SimHei')
    ax1.set_title('四元数的四个分量\nq = 1 + 2i + 3j + 4k', fontsize=14, fontproperties='SimHei')
    ax1.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}', ha='center', va='bottom', fontsize=11)

    # 子图2: 3D空间中的虚部向量
    ax2 = fig.add_subplot(132, projection='3d')
    origin = [0, 0, 0]

    # 绘制虚部向量
    arrow = Arrow3D(0, 0, 0, q.b, q.c, q.d,
                    mutation_scale=20, lw=3, arrowstyle="-|>", color="purple")
    ax2.add_artist(arrow)

    # 绘制坐标轴
    axis_length = 5
    ax2.quiver(0, 0, 0, axis_length, 0, 0, color='blue', alpha=0.6, arrow_length_ratio=0.1)
    ax2.quiver(0, 0, 0, 0, axis_length, 0, color='green', alpha=0.6, arrow_length_ratio=0.1)
    ax2.quiver(0, 0, 0, 0, 0, axis_length, color='orange', alpha=0.6, arrow_length_ratio=0.1)

    ax2.text(axis_length, 0, 0, 'i', fontsize=14, color='blue')
    ax2.text(0, axis_length, 0, 'j', fontsize=14, color='green')
    ax2.text(0, 0, axis_length, 'k', fontsize=14, color='orange')

    ax2.scatter([q.b], [q.c], [q.d], color='purple', s=100)
    ax2.text(q.b, q.c, q.d, f'  ({q.b}, {q.c}, {q.d})', fontsize=10)

    ax2.set_xlabel('i', fontsize=12)
    ax2.set_ylabel('j', fontsize=12)
    ax2.set_zlabel('k', fontsize=12)
    ax2.set_title('虚部在3D空间的表示', fontsize=14, fontproperties='SimHei')

    # 子图3: 四元数的模长
    ax3 = fig.add_subplot(133)
    q_list = [
        Quaternion(1, 0, 0, 0),
        Quaternion(1, 1, 0, 0),
        Quaternion(1, 1, 1, 0),
        Quaternion(1, 2, 3, 4),
    ]
    labels = ['1+0i+0j+0k', '1+1i+0j+0k', '1+1i+1j+0k', '1+2i+3j+4k']
    magnitudes = [q.abs() for q in q_list]

    bars = ax3.bar(range(len(labels)), magnitudes, color='teal', alpha=0.7, edgecolor='black', linewidth=2)
    ax3.set_xticks(range(len(labels)))
    ax3.set_xticklabels(labels, rotation=15, ha='right')
    ax3.set_ylabel('模长 |q|', fontsize=12, fontproperties='SimHei')
    ax3.set_title('四元数的模长\n|q| = √(a²+b²+c²+d²)', fontsize=14, fontproperties='SimHei')
    ax3.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for bar, mag in zip(bars, magnitudes):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{mag:.2f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    return fig


def visualize_quaternion_multiplication():
    """可视化四元数乘法"""
    fig = plt.figure(figsize=(15, 5))

    q1 = Quaternion(1, 1, 0, 0)
    q2 = Quaternion(0, 1, 1, 0)
    q_result = q1 * q2

    # 子图1: 输入四元数
    ax1 = fig.add_subplot(131)
    x = np.arange(4)
    width = 0.35

    q1_vals = [q1.a, q1.b, q1.c, q1.d]
    q2_vals = [q2.a, q2.b, q2.c, q2.d]

    ax1.bar(x - width/2, q1_vals, width, label='q1', color='skyblue', edgecolor='black')
    ax1.bar(x + width/2, q2_vals, width, label='q2', color='salmon', edgecolor='black')

    ax1.set_xticks(x)
    ax1.set_xticklabels(['a', 'b(i)', 'c(j)', 'd(k)'])
    ax1.set_ylabel('数值', fontsize=12, fontproperties='SimHei')
    ax1.set_title(f'输入四元数\nq1 = {q1}\nq2 = {q2}', fontsize=12, fontproperties='SimHei')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # 子图2: 乘法结果
    ax2 = fig.add_subplot(132)
    result_vals = [q_result.a, q_result.b, q_result.c, q_result.d]
    colors = ['red', 'blue', 'green', 'orange']

    bars = ax2.bar(['a', 'b(i)', 'c(j)', 'd(k)'], result_vals,
                    color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax2.set_ylabel('数值', fontsize=12, fontproperties='SimHei')
    ax2.set_title(f'乘法结果\nq1 × q2 = {q_result}', fontsize=12, fontproperties='SimHei')
    ax2.grid(axis='y', alpha=0.3)
    ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

    # 添加数值标签
    for bar, val in zip(bars, result_vals):
        height = bar.get_height()
        va = 'bottom' if height >= 0 else 'top'
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}', ha='center', va=va, fontsize=11)

    # 子图3: 乘法公式说明
    ax3 = fig.add_subplot(133)
    ax3.axis('off')

    formula_text = """
    四元数乘法规则:

    i² = j² = k² = ijk = -1

    ij = k,  jk = i,  ki = j
    ji = -k, kj = -i, ik = -j

    对于 q1×q2:

    a = a1·a2 - b1·b2 - c1·c2 - d1·d2
    b = a1·b2 + b1·a2 + c1·d2 - d1·c2
    c = a1·c2 + c1·a2 + d1·b2 - b1·d2
    d = a1·d2 + d1·a2 + b1·c2 - c1·b2

    注意: 四元数乘法不满足交换律!
    q1×q2 ≠ q2×q1
    """

    ax3.text(0.1, 0.5, formula_text, fontsize=11, verticalalignment='center',
             family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig


def demonstrate_color_representation():
    """演示如何用四元数表示颜色"""
    fig = plt.figure(figsize=(15, 8))

    # 创建一些示例颜色
    colors_rgb = [
        (255, 0, 0),      # 红色
        (0, 255, 0),      # 绿色
        (0, 0, 255),      # 蓝色
        (255, 255, 0),    # 黄色
        (255, 0, 255),    # 品红
        (0, 255, 255),    # 青色
    ]

    color_names = ['红色', '绿色', '蓝色', '黄色', '品红', '青色']

    # 转换为四元数 (实部=0, i=R, j=G, k=B)
    quaternions = [Quaternion(0, r/255, g/255, b/255) for r, g, b in colors_rgb]

    # 子图1: RGB值
    ax1 = fig.add_subplot(231)
    for i, ((r, g, b), name) in enumerate(zip(colors_rgb, color_names)):
        ax1.bar([i*3, i*3+1, i*3+2], [r, g, b],
                color=['red', 'green', 'blue'], alpha=0.6, width=0.8)

    ax1.set_ylabel('像素值 (0-255)', fontsize=12, fontproperties='SimHei')
    ax1.set_title('RGB颜色表示', fontsize=14, fontproperties='SimHei')
    ax1.set_xticks([i*3+0.5 for i in range(len(color_names))])
    ax1.set_xticklabels(color_names, fontproperties='SimHei')
    ax1.grid(axis='y', alpha=0.3)

    # 子图2: 四元数表示
    ax2 = fig.add_subplot(232)
    for i, (q, name) in enumerate(zip(quaternions, color_names)):
        ax2.bar([i*4, i*4+1, i*4+2, i*4+3], [q.a, q.b, q.c, q.d],
                color=['gray', 'red', 'green', 'blue'], alpha=0.6, width=0.8)

    ax2.set_ylabel('四元数分量值', fontsize=12, fontproperties='SimHei')
    ax2.set_title('四元数颜色表示\nq = 0 + (R/255)i + (G/255)j + (B/255)k',
                  fontsize=14, fontproperties='SimHei')
    ax2.set_xticks([i*4+1.5 for i in range(len(color_names))])
    ax2.set_xticklabels(color_names, fontproperties='SimHei')
    ax2.grid(axis='y', alpha=0.3)

    # 子图3: 3D空间中的颜色向量
    ax3 = fig.add_subplot(233, projection='3d')

    for q, (r, g, b), name in zip(quaternions, colors_rgb, color_names):
        ax3.scatter([q.b], [q.c], [q.d],
                   color=(r/255, g/255, b/255), s=200, edgecolors='black', linewidth=2)
        ax3.text(q.b, q.c, q.d, f'  {name}', fontproperties='SimHei')

    ax3.set_xlabel('i (Red)', fontsize=12, color='red')
    ax3.set_ylabel('j (Green)', fontsize=12, color='green')
    ax3.set_zlabel('k (Blue)', fontsize=12, color='blue')
    ax3.set_title('颜色在四元数空间的分布', fontsize=14, fontproperties='SimHei')

    # 子图4-6: 实际颜色显示 (只显示前3种)
    for idx, ((r, g, b), name, q) in enumerate(zip(colors_rgb[:3], color_names[:3], quaternions[:3])):
        ax = fig.add_subplot(2, 3, 4 + idx)
        ax.imshow([[(r/255, g/255, b/255)]])
        ax.axis('off')
        ax.set_title(f'{name}\n{q}', fontsize=10, fontproperties='SimHei')

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    print("=" * 60)
    print("四元数可视化教程")
    print("Quaternion Visualization Tutorial")
    print("=" * 60)

    # 1. 四元数基本结构
    print("\n生成图1: 四元数的基本结构...")
    fig1 = visualize_quaternion_structure()
    fig1.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/1_quaternion_structure.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/1_quaternion_structure.png")

    # 2. 四元数乘法
    print("\n生成图2: 四元数乘法...")
    fig2 = visualize_quaternion_multiplication()
    fig2.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/2_quaternion_multiplication.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/2_quaternion_multiplication.png")

    # 3. 颜色的四元数表示
    print("\n生成图3: 颜色的四元数表示...")
    fig3 = demonstrate_color_representation()
    fig3.savefig('/home/user/Quaternion-Sparse-Coding/visualizations/3_color_quaternion.png',
                 dpi=150, bbox_inches='tight')
    print("✓ 保存为: visualizations/3_color_quaternion.png")

    print("\n" + "=" * 60)
    print("所有可视化图像已生成!")
    print("=" * 60)

    # 演示一些计算
    print("\n【四元数计算示例】")
    q1 = Quaternion(1, 2, 3, 4)
    q2 = Quaternion(2, 1, 0, 1)

    print(f"\nq1 = {q1}")
    print(f"q2 = {q2}")
    print(f"|q1| = {q1.abs():.4f}")
    print(f"|q2| = {q2.abs():.4f}")
    print(f"\nq1 × q2 = {q1 * q2}")
    print(f"q2 × q1 = {q2 * q1}")
    print("\n注意: q1×q2 ≠ q2×q1 (不满足交换律)")

    plt.show()
