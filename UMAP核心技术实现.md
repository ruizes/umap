# UMAP核心技术实现文档

## 1. UMAP算法概述

### 1.1 什么是UMAP

UMAP（Uniform Manifold Approximation and Projection）是一种基于流形学习的降维算法，由Leland McInnes等人于2018年提出。与t-SNE相比，UMAP具有以下优势：

- **更快的计算速度**：适用于大规模数据集
- **更好的全局结构保留**：不仅保留局部结构，也能更好地保留全局结构
- **可扩展性**：支持多种距离度量和自定义度量
- **监督降维**：支持使用标签信息进行监督降维

### 1.2 核心思想

UMAP基于以下三个核心假设：

1. **流形假设**：数据点位于一个低维流形上
2. **局部连通性假设**：流形是局部连通的
3. **黎曼度量假设**：流形上的黎曼度量是局部常数

UMAP的目标是找到一个低维嵌入，使得：
- 高维空间中的邻近点在低维空间中仍然邻近
- 高维空间中的距离关系在低维空间中得到保留

---

## 2. UMAP算法流程

UMAP算法主要分为两个阶段：

### 阶段一：构建模糊单纯集（Fuzzy Simplicial Set）

```
输入数据 → k近邻搜索 → 局部距离归一化 → 计算隶属度 → 模糊单纯集
```

### 阶段二：低维嵌入优化

```
模糊单纯集 → 初始化嵌入 → 交叉熵优化 → 低维嵌入结果
```

---

## 3. 核心技术实现详解

### 3.1 k近邻搜索

**文件位置**: `umap/umap_.py` - `nearest_neighbors()` 函数

UMAP使用近似最近邻搜索来构建k近邻图。对于大规模数据，使用PyNNDescent库进行高效的近似最近邻搜索。

```python
def nearest_neighbors(
    X,
    n_neighbors,
    metric,
    metric_kwds,
    angular,
    random_state,
    low_memory=True,
    use_pynndescent=True,
    n_jobs=-1,
    verbose=False,
):
    """
    计算每个数据点的k近邻
    
    参数:
        X: 输入数据矩阵 (n_samples, n_features)
        n_neighbors: 近邻数量
        metric: 距离度量
        metric_kwds: 距离度量参数
        angular: 是否使用角距离
        random_state: 随机状态
        low_memory: 低内存模式
        use_pynndescent: 是否使用PyNNDescent
        n_jobs: 并行作业数
        verbose: 详细输出
    
    返回:
        knn_indices: 近邻索引矩阵 (n_samples, n_neighbors)
        knn_dists: 近邻距离矩阵 (n_samples, n_neighbors)
        knn_search_index: 近邻搜索索引
    """
```

**关键实现细节**：

1. **小数据优化**：当样本数小于4096时，使用精确的距离计算
2. **大数据优化**：使用PyNNDescent进行近似最近邻搜索
3. **随机投影森林**：用于加速近邻搜索

### 3.2 局部距离归一化

**文件位置**: `umap/umap_.py` - `smooth_knn_dist()` 函数

这是UMAP的核心技术之一。UMAP不使用全局固定的距离阈值，而是为每个数据点学习一个局部的距离尺度。

```python
@numba.njit(
    locals={
        "psum": numba.types.float32,
        "lo": numba.types.float32,
        "mid": numba.types.float32,
        "hi": numba.types.float32,
    },
    parallel=True,
)
def smooth_knn_dist(distances, k, n_iter=64, local_connectivity=1.0, bandwidth=1.0):
    """
    计算k近邻距离的连续版本
    
    核心思想：为每个数据点找到一个距离尺度σ，使得
    该点的"有效邻居数"约等于k。
    
    参数:
        distances: 近邻距离矩阵 (n_samples, n_neighbors)
        k: 目标近邻数
        n_iter: 二分搜索迭代次数
        local_connectivity: 局部连通性（假设至少有local_connectivity个近邻）
        bandwidth: 带宽参数
    
    返回:
        result: 每个点的距离尺度σ (n_samples,)
        rho: 每个点到第local_connectivity个近邻的距离 (n_samples,)
    """
```

**数学原理**：

对于每个数据点i，我们希望找到σ_i使得：

$$\sum_{j \in \text{NN}(i)} \exp\left(-\frac{d(i,j) - \rho_i}{\sigma_i}\right) = \log_2(k)$$

其中：
- $\rho_i$ 是点i到第local_connectivity个近邻的距离（确保局部连通性）
- $\sigma_i$ 是需要学习的距离尺度

**实现细节**：

1. **ρ的计算**：取第local_connectivity个近邻的距离，确保局部连通性
2. **σ的计算**：使用二分搜索找到满足条件的σ值
3. **并行计算**：使用Numba的parallel=True进行并行加速

### 3.3 隶属度计算

**文件位置**: `umap/umap_.py` - `compute_membership_strengths()` 函数

计算每个边（数据点对）的隶属度强度，构建模糊单纯集。

```python
@numba.njit(
    locals={
        "knn_dists": numba.types.float32[:, ::1],
        "sigmas": numba.types.float32[::1],
        "rhos": numba.types.float32[::1],
        "val": numba.types.float32,
    },
    parallel=True,
)
def compute_membership_strengths(
    knn_indices,
    knn_dists,
    sigmas,
    rhos,
    return_dists=False,
    bipartite=False,
):
    """
    计算模糊单纯集的1-骨架的隶属度强度
    
    参数:
        knn_indices: 近邻索引矩阵
        knn_dists: 近邻距离矩阵
        sigmas: 距离尺度参数
        rhos: 局部连通性参数
        return_dists: 是否返回距离
        bipartite: 是否为二分图
    
    返回:
        rows, cols, vals: 稀疏矩阵的COO格式数据
        dists: 距离矩阵（可选）
    """
```

**隶属度计算公式**：

对于边(i, j)，从i到j的隶属度为：

$$\mu_{i \to j} = \exp\left(-\frac{d(i,j) - \rho_i}{\sigma_i}\right)$$

**关键实现**：

1. **自环处理**：点到自身的隶属度为0
2. **距离小于ρ的情况**：隶属度为1（确保局部连通性）
3. **稀疏矩阵表示**：使用COO格式存储稀疏矩阵

### 3.4 模糊单纯集构建

**文件位置**: `umap/umap_.py` - `fuzzy_simplicial_set()` 函数

这是UMAP的核心函数，将局部的模糊单纯集组合成全局的模糊单纯集。

```python
def fuzzy_simplicial_set(
    X,
    n_neighbors,
    random_state,
    metric,
    metric_kwds={},
    knn_indices=None,
    knn_dists=None,
    angular=False,
    set_op_mix_ratio=1.0,
    local_connectivity=1.0,
    apply_set_operations=True,
    verbose=False,
    return_dists=None,
):
    """
    构建模糊单纯集
    
    流程：
    1. 计算k近邻
    2. 计算局部距离尺度σ和ρ
    3. 计算隶属度强度
    4. 组合局部模糊单纯集
    
    参数:
        X: 输入数据
        n_neighbors: 近邻数
        random_state: 随机状态
        metric: 距离度量
        set_op_mix_ratio: 集操作混合比例（0=交集，1=并集）
        local_connectivity: 局部连通性
    
    返回:
        result: 模糊单纯集的邻接矩阵（稀疏矩阵）
        sigmas: 距离尺度参数
        rhos: 局部连通性参数
    """
```

**集操作实现**：

UMAP使用模糊集操作来组合局部模糊单纯集：

```python
# 模糊交集（乘积t-范数）
prod_matrix = result.multiply(transpose)

# 模糊并集
union = result + transpose - prod_matrix

# 混合操作
result = (
    set_op_mix_ratio * union
    + (1.0 - set_op_mix_ratio) * prod_matrix
)
```

**数学原理**：

- **模糊交集**：$A \cap B = A \odot B$（乘积t-范数）
- **模糊并集**：$A \cup B = A + B - A \odot B$（概率和）
- **混合操作**：通过set_op_mix_ratio参数插值

### 3.5 低维嵌入优化

#### 3.5.1 参数拟合

**文件位置**: `umap/umap_.py` - `find_ab_params()` 函数

UMAP使用一个参数化的曲线来近似高维空间中的距离-相似度关系。

```python
def find_ab_params(spread, min_dist):
    """
    拟合低维模糊单纯集构建中使用的可微曲线的a, b参数
    
    我们希望找到一条曲线，能够最好地拟合偏移指数衰减：
    y = 1.0 / (1.0 + a * x^(2*b))
    
    参数:
        spread: 嵌入的扩展尺度
        min_dist: 嵌入点之间的最小距离
    
    返回:
        a, b: 拟合的参数
    """
```

**曲线拟合**：

目标是拟合以下曲线：

$$y = \frac{1}{1 + a \cdot x^{2b}}$$

使其匹配：

$$y = \begin{cases} 
1 & \text{if } x < \text{min_dist} \\
\exp\left(-\frac{x - \text{min_dist}}{\text{spread}}\right) & \text{otherwise}
\end{cases}$$

#### 3.5.2 嵌入初始化

**文件位置**: `umap/umap_.py` - `simplicial_set_embedding()` 函数

UMAP支持多种初始化方式：

1. **谱初始化** (`spectral`)：使用图拉普拉斯的特征向量初始化
2. **随机初始化** (`random`)：随机均匀分布
3. **PCA初始化** (`pca`)：使用PCA的前n_components
4. **自定义初始化**：用户提供的numpy数组

```python
# 谱初始化
embedding = spectral_layout(
    data,
    graph,
    n_components,
    random_state,
    metric=metric,
    metric_kwds=metric_kwds,
)

# 添加噪声避免局部最优
embedding = noisy_scale_coords(
    embedding, random_state, max_coord=10, noise=0.0001
)
```

#### 3.5.3 交叉熵优化

**文件位置**: `umap/layouts.py` - `optimize_layout_euclidean()` 函数

这是UMAP的核心优化步骤，使用随机梯度下降（SGD）最小化交叉熵损失。

**损失函数**：

UMAP最小化以下交叉熵损失：

$$\mathcal{L} = \sum_{(i,j) \in E} \mu_{ij} \log\left(\frac{\mu_{ij}}{q_{ij}}\right) + (1 - \mu_{ij}) \log\left(\frac{1 - \mu_{ij}}{1 - q_{ij}}\right)$$

其中：
- $\mu_{ij}$ 是高维空间中边(i,j)的隶属度
- $q_{ij}$ 是低维空间中边(i,j)的相似度，定义为：
  $$q_{ij} = \frac{1}{1 + a \cdot d_{\text{low}}(i,j)^{2b}}$$

**负采样**：

为了提高效率，UMAP使用负采样技术：

```python
# 正样本：根据隶属度采样
# 负样本：随机采样非邻居点

# 每个正样本对应negative_sample_rate个负样本
```

**优化算法**：

```python
@numba.njit(fastmath=True)
def optimize_layout_euclidean(
    head_embedding,
    tail_embedding,
    head,
    tail,
    n_epochs,
    n_vertices,
    epochs_per_sample,
    a,
    b,
    rng_state,
    gamma=1.0,
    initial_alpha=1.0,
    negative_sample_rate=5,
    parallel=False,
    verbose=False,
    densmap=False,
    densmap_kwds={},
    tqdm_kwds={},
    move_other=True,
):
    """
    使用欧氏距离优化低维嵌入
    
    参数:
        head_embedding, tail_embedding: 头尾嵌入（初始时相同）
        head, tail: 边的端点索引
        n_epochs: 训练轮数
        epochs_per_sample: 每个样本的训练轮数（根据隶属度加权）
        a, b: 曲线参数
        gamma: 负样本权重
        initial_alpha: 初始学习率
        negative_sample_rate: 负采样率
    
    返回:
        优化后的嵌入
    """
```

**梯度计算**：

对于正样本边(i,j)：

$$\frac{\partial \mathcal{L}}{\partial y_i} = \mu_{ij} \cdot \frac{2ab \cdot d^{2b-2}}{1 + a \cdot d^{2b}} \cdot (y_i - y_j)$$

对于负样本边(i,k)：

$$\frac{\partial \mathcal{L}}{\partial y_i} = -\gamma \cdot \frac{2ab \cdot d^{2b-2}}{(1 + a \cdot d^{2b})(a \cdot d^{2b})} \cdot (y_i - y_k)$$

---

## 4. 关键代码文件结构

```
umap/
├── __init__.py          # 模块入口
├── umap_.py             # 核心UMAP类和主要算法
├── layouts.py           # 嵌入优化算法
├── distances.py         # 距离度量实现
├── sparse.py            # 稀疏矩阵操作
├── spectral.py          # 谱初始化
├── utils.py             # 工具函数
└── parametric_umap.py   # 参数化UMAP（神经网络版本）
```

### 4.1 UMAP类

**文件位置**: `umap/umap_.py` - `UMAP` 类

UMAP类继承自sklearn的BaseEstimator，提供了标准的fit/transform接口。

**主要参数**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_neighbors` | 15 | 近邻数，控制局部/全局平衡 |
| `n_components` | 2 | 目标维度 |
| `metric` | 'euclidean' | 距离度量 |
| `n_epochs` | None | 训练轮数（None时自动选择） |
| `learning_rate` | 1.0 | 学习率 |
| `init` | 'spectral' | 初始化方式 |
| `min_dist` | 0.1 | 嵌入点最小距离 |
| `spread` | 1.0 | 嵌入扩展尺度 |
| `set_op_mix_ratio` | 1.0 | 集操作混合比例 |
| `local_connectivity` | 1.0 | 局部连通性 |
| `repulsion_strength` | 1.0 | 排斥力强度 |
| `negative_sample_rate` | 5 | 负采样率 |
| `random_state` | None | 随机种子 |
| `verbose` | False | 详细输出 |

**主要方法**：

```python
class UMAP(BaseEstimator, ClassNamePrefixFeaturesOutMixin):
    def fit(self, X, y=None, **kwargs):
        """拟合模型"""
        
    def fit_transform(self, X, y=None, **kwargs):
        """拟合并返回嵌入结果"""
        
    def transform(self, X, **kwargs):
        """变换新数据"""
        
    def inverse_transform(self, X, **kwargs):
        """逆变换（从低维回到高维）"""
```

### 4.2 距离度量

**文件位置**: `umap/distances.py`

UMAP支持丰富的距离度量，包括：

**连续距离**：
- `euclidean` / `l2`：欧氏距离
- `manhattan` / `l1` / `taxicab`：曼哈顿距离
- `chebyshev` / `linf`：切比雪夫距离
- `minkowski`：闵可夫斯基距离
- `seuclidean`：标准化欧氏距离
- `wminkowski`：加权闵可夫斯基距离
- `mahalanobis`：马氏距离
- `cosine`：余弦距离
- `correlation`：相关距离
- `canberra`：堪培拉距离
- `braycurtis`：布雷-柯蒂斯距离
- `hellinger`：海林格距离
- `haversine`：半正矢距离（经纬度）

**二进制距离**：
- `hamming`：汉明距离
- `jaccard`：杰卡德距离
- `dice`：骰子系数
- `matching`：匹配距离
- `kulsinski`：库尔辛斯基距离
- `rogerstanimoto`：罗杰斯-谷本距离
- `russellrao`：拉塞尔-雷奥距离
- `sokalsneath`：索卡尔-斯尼思距离
- `sokalmichener`：索卡尔-米切纳距离
- `yule`：尤尔距离

**特殊距离**：
- `poincare`：庞加莱距离（双曲空间）
- `ll_dirichlet`：狄利克雷对数似然距离
- `symmetric_kl`：对称KL散度

**Numba优化**：

所有距离函数都使用`@numba.njit()`装饰器进行JIT编译，大幅提高计算速度。

---

## 5. 算法流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                         UMAP算法流程                              │
└─────────────────────────────────────────────────────────────────┘

输入数据 X ∈ R^(n×d)
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Step 1: k近邻搜索                                               │
│  ─────────────────────────────────────────────────────────────  │
│  - 小数据(n<4096): 精确距离计算 + 排序                           │
│  - 大数据: PyNNDescent近似最近邻搜索                            │
│  - 输出: knn_indices, knn_dists                                 │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Step 2: 局部距离归一化                                          │
│  ─────────────────────────────────────────────────────────────  │
│  - 计算ρ_i: 到第local_connectivity个近邻的距离                  │
│  - 二分搜索σ_i: 满足 Σ exp(-(d-ρ_i)/σ_i) = log2(k)            │
│  - 输出: sigmas, rhos                                           │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Step 3: 计算隶属度强度                                          │
│  ─────────────────────────────────────────────────────────────  │
│  - μ_{i→j} = exp(-(d(i,j)-ρ_i)/σ_i)                            │
│  - 构建有向模糊图                                                │
│  - 输出: 稀疏邻接矩阵                                            │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Step 4: 构建全局模糊单纯集                                      │
│  ─────────────────────────────────────────────────────────────  │
│  - 对称化: μ_{ij} = μ_{i→j} ∪ μ_{j→i}                          │
│  - 模糊并集: A ∪ B = A + B - A⊙B                                │
│  - 模糊交集: A ∩ B = A⊙B                                        │
│  - 输出: 无向模糊图 graph_                                       │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Step 5: 嵌入初始化                                              │
│  ─────────────────────────────────────────────────────────────  │
│  - spectral: 图拉普拉斯特征向量                                  │
│  - random: 均匀随机分布                                          │
│  - pca: PCA降维结果                                              │
│  - 输出: 初始嵌入 embedding                                      │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Step 6: 交叉熵优化                                              │
│  ─────────────────────────────────────────────────────────────  │
│  - 拟合a, b参数: 1/(1+a·d^(2b)) ≈ exp(-d)                      │
│  - 随机梯度下降(SGD)                                             │
│  - 正样本: 根据隶属度采样                                        │
│  - 负样本: 随机采样非邻居                                        │
│  - 学习率衰减                                                    │
│  - 输出: 优化后的低维嵌入                                        │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
   输出: Y ∈ R^(n×n_components)
```

---

## 6. 关键技术要点

### 6.1 局部距离尺度

UMAP的核心创新之一是为每个数据点学习独立的距离尺度σ_i，而不是使用全局固定的尺度。这使得UMAP能够：

1. **适应不同密度区域**：在高密度区域使用较小的σ，在低密度区域使用较大的σ
2. **保留局部结构**：确保每个点都有大致相同数量的"有效邻居"
3. **鲁棒性**：对噪声和离群点更不敏感

### 6.2 模糊单纯集

UMAP使用模糊单纯集来建模数据的拓扑结构：

1. **1-骨架**：由数据点（0-单纯形）和边（1-单纯形）组成
2. **隶属度**：每条边都有一个[0,1]之间的隶属度，表示边的"强度"
3. **模糊集操作**：使用模糊并集和交集来组合局部结构

### 6.3 交叉熵损失

UMAP使用交叉熵作为损失函数，这与t-SNE的KL散度不同：

1. **对称性**：交叉熵对高相似度和低相似度的边都给予关注
2. **数值稳定性**：避免了KL散度在极端情况下的数值问题
3. **负采样**：通过负采样技术提高计算效率

### 6.4 计算效率

UMAP通过多种技术提高计算效率：

1. **近似最近邻**：使用PyNNDescent进行O(n log n)的近似近邻搜索
2. **Numba JIT**：核心计算函数使用Numba编译加速
3. **并行计算**：支持多线程并行
4. **低内存模式**：针对内存受限环境的优化

---

## 7. 与t-SNE的对比

| 特性 | UMAP | t-SNE |
|------|------|-------|
| 理论基础 | 流形学习、拓扑学 | 概率分布、信息论 |
| 计算复杂度 | O(n log n) | O(n²) 或 O(n log n)（近似） |
| 全局结构 | 较好保留 | 较差 |
| 大规模数据 | 支持 | 有限支持 |
| 监督降维 | 支持 | 不支持（原生） |
| 自定义度量 | 支持 | 有限支持 |
| 逆变换 | 支持 | 不支持 |

---

## 8. 代码示例

### 8.1 基本使用

```python
import umap
from sklearn.datasets import load_digits

# 加载数据
digits = load_digits()
data = digits.data
labels = digits.target

# 创建UMAP实例
reducer = umap.UMAP(
    n_neighbors=15,
    n_components=2,
    metric='euclidean',
    min_dist=0.1,
    random_state=42
)

# 拟合并变换
embedding = reducer.fit_transform(data)

# 变换新数据
new_embedding = reducer.transform(new_data)
```

### 8.2 监督降维

```python
# 使用标签信息进行监督降维
reducer = umap.UMAP(
    n_neighbors=15,
    n_components=2,
    target_metric='categorical',
    target_weight=0.5  # 平衡数据结构和标签信息
)

embedding = reducer.fit_transform(data, y=labels)
```

### 8.3 自定义距离度量

```python
import numba
import numpy as np

# 自定义距离函数（必须使用numba.jit装饰）
@numba.njit(fastmath=True)
def custom_distance(x, y):
    """自定义距离度量"""
    result = 0.0
    for i in range(x.shape[0]):
        result += np.abs(x[i] - y[i]) ** 1.5
    return result ** (1/1.5)

# 使用自定义距离
reducer = umap.UMAP(metric=custom_distance)
embedding = reducer.fit_transform(data)
```

---

## 9. 参考资料

1. **原论文**: McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426.

2. **官方文档**: https://umap-learn.readthedocs.io/

3. **GitHub仓库**: https://github.com/lmcinnes/umap

---

## 10. 附录：核心函数索引

| 函数名 | 文件位置 | 功能描述 |
|--------|----------|----------|
| `UMAP.fit()` | `umap/umap_.py` | 拟合UMAP模型 |
| `UMAP.transform()` | `umap/umap_.py` | 变换新数据 |
| `nearest_neighbors()` | `umap/umap_.py` | k近邻搜索 |
| `smooth_knn_dist()` | `umap/umap_.py` | 局部距离归一化 |
| `compute_membership_strengths()` | `umap/umap_.py` | 计算隶属度 |
| `fuzzy_simplicial_set()` | `umap/umap_.py` | 构建模糊单纯集 |
| `simplicial_set_embedding()` | `umap/umap_.py` | 低维嵌入 |
| `optimize_layout_euclidean()` | `umap/layouts.py` | SGD优化 |
| `find_ab_params()` | `umap/umap_.py` | 拟合a,b参数 |
| `spectral_layout()` | `umap/spectral.py` | 谱初始化 |
