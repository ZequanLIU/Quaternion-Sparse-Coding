# 四元数可视化工具 | Quaternion Visualization Tools

本目录包含帮助初学者理解四元数代数及其在彩色图像处理中应用的可视化工具。

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行可视化脚本

#### 脚本A: 四元数基础概念

```bash
python quaternion_basics.py
```

**输出图像**:
- `1_quaternion_structure.png` - 四元数的四个分量和3D表示
- `2_quaternion_multiplication.png` - 四元数乘法演示
- `3_color_quaternion.png` - 颜色的四元数表示

**内容**:
- ✅ 四元数 q = a + bi + cj + dk 的结构
- ✅ 虚部在3D空间的几何表示
- ✅ 四元数模长 |q| = √(a²+b²+c²+d²)
- ✅ 四元数乘法规则和计算
- ✅ RGB颜色到四元数的映射

#### 脚本B: 四元数图像处理

```bash
python quaternion_image_demo.py
```

**输出图像**:
- `4_quaternion_image_decomposition.png` - 彩色图像的四元数分解
- `5_quaternion_patches.png` - 图像块(patch)的四元数表示
- `6_sparse_coding_concept.png` - K-QSVD稀疏编码流程

**内容**:
- ✅ 彩色图像如何转换为四元数矩阵
- ✅ 实部、R通道(i)、G通道(j)、B通道(k)的分解
- ✅ 8×8 patch的提取和向量化
- ✅ 稀疏编码的完整流程: 输入 → 四元数 → 字典 → 稀疏系数 → 重建

---

## 📊 生成的可视化图像

运行脚本后,你会看到以下6张图像:

### 图1: 四元数结构 (1_quaternion_structure.png)

展示一个四元数 q = 1 + 2i + 3j + 4k 的:
- 四个分量的柱状图
- 虚部向量在3D空间的表示
- 不同四元数的模长对比

### 图2: 四元数乘法 (2_quaternion_multiplication.png)

演示两个四元数相乘:
- 输入四元数 q1 和 q2
- 乘积 q1×q2 的结果
- 乘法公式和规则说明

### 图3: 颜色表示 (3_color_quaternion.png)

展示6种基本颜色:
- RGB像素值
- 对应的四元数分量
- 在四元数空间的3D分布
- 实际颜色显示

### 图4: 图像分解 (4_quaternion_image_decomposition.png)

完整展示彩色图像的四元数表示:
- 原始RGB图像
- 四元数的四个分量 (实部、i、j、k)
- 四元数模长图
- 各个颜色通道的灰度图

### 图5: 图像块 (5_quaternion_patches.png)

演示patch提取和表示:
- 从图像中提取8×8的patch
- patch的四元数矩阵表示
- 各分量的可视化
- 向量化后的表示

### 图6: 稀疏编码 (6_sparse_coding_concept.png)

K-QSVD算法的完整流程:
- 输入图像块
- 转换为四元数向量
- 字典原子显示
- 稀疏系数可视化
- 重建过程和结果

---

## 🔧 自定义和实验

### 修改示例

你可以编辑脚本来进行自己的实验:

**1. 改变四元数的值**

在 `quaternion_basics.py` 中:

```python
q = Quaternion(1, 2, 3, 4)  # 修改这些值
```

**2. 使用自己的图像**

在 `quaternion_image_demo.py` 中的 `create_demo_image()` 函数:

```python
# 替换为:
from PIL import Image
rgb_img = np.array(Image.open('your_image.jpg'))
```

**3. 调整patch大小**

```python
patch_size = 16  # 改为16×16
```

---

## 📚 代码结构

### quaternion_basics.py

**主要类**:
- `Quaternion`: 四元数类,实现基本运算
  - `__mul__`: 四元数乘法 (对应 Qmult.m)
  - `abs()`: 模长计算 (对应 Q_abs.m)
  - `conjugate()`: 共轭

**可视化函数**:
- `visualize_quaternion_structure()`: 四元数结构
- `visualize_quaternion_multiplication()`: 乘法演示
- `demonstrate_color_representation()`: 颜色表示

### quaternion_image_demo.py

**主要类**:
- `QuaternionImage`: 四元数图像类
  - `to_rgb()`: 转换回RGB
  - `magnitude()`: 计算模长
  - `get_channel()`: 获取指定分量

**可视化函数**:
- `visualize_quaternion_decomposition()`: 图像分解
- `visualize_image_patches()`: patch表示
- `visualize_sparse_coding_concept()`: 稀疏编码流程

---

## 🎓 学习建议

### 第1步: 理解四元数基础

1. 运行 `quaternion_basics.py`
2. 观察四元数的四个分量
3. 理解3D空间的表示
4. 注意乘法不满足交换律

### 第2步: 理解颜色表示

1. 观察 `3_color_quaternion.png`
2. 理解 RGB → 四元数的映射
3. 看看颜色在3D空间的分布

### 第3步: 理解图像处理

1. 运行 `quaternion_image_demo.py`
2. 观察图像如何分解为四个分量
3. 理解patch的提取过程
4. 理解向量化的概念

### 第4步: 理解稀疏编码

1. 仔细观察 `6_sparse_coding_concept.png`
2. 理解输入 → 四元数 → 稀疏表示 → 重建的流程
3. 注意稀疏系数只有少数非零
4. 理解字典的作用

### 第5步: 运行MATLAB代码

1. 参考 `../TUTORIAL_CN.md`
2. 运行 `main_DictTraining.m`
3. 对照可视化理解代码
4. 尝试修改参数

---

## 💡 技巧和注意事项

### 中文显示问题

如果图像中的中文显示为方框,可能需要安装中文字体:

**Linux**:
```bash
sudo apt-get install fonts-wqy-zenhei
```

**macOS**:
中文字体通常已预装

**Windows**:
已有SimHei字体,应该正常显示

### 图像保存

所有图像默认保存为150 DPI的PNG格式,适合:
- 在屏幕上查看
- 插入PPT演示
- 打印(A4纸大小)

如需更高分辨率:

```python
fig.savefig('output.png', dpi=300)  # 改为300 DPI
```

### 性能

脚本运行很快(通常<5秒),因为:
- 只生成演示用的小图像
- 不执行实际的K-QSVD训练

实际的字典训练需要在MATLAB中运行。

---

## 🔗 相关文件

- `../TUTORIAL_CN.md` - 完整的初学者教程
- `../Quaternion dictionary training in KQSVD/` - MATLAB实现
- `../README.md` - 项目主README

---

## ❓ 常见问题

**Q: 需要MATLAB吗?**

A: 这些可视化脚本**不需要MATLAB**,只需要Python。但要运行实际的K-QSVD算法需要MATLAB。

**Q: 可以用自己的图像吗?**

A: 可以!修改 `create_demo_image()` 函数,加载你自己的图像。

**Q: 输出的图像可以用于论文或报告吗?**

A: 可以!这些可视化就是为学习和展示设计的。

**Q: 可视化和MATLAB代码对应吗?**

A: 是的!Python类 `Quaternion` 的 `__mul__` 方法对应 `Qmult.m`,`abs()` 方法对应 `Q_abs.m` 等。

---

**Happy Learning! 🎉**

如有问题,请参考 `TUTORIAL_CN.md` 或查看代码中的详细注释。
