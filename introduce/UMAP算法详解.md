# UMAP 算法详解与核心代码分析

## 目录

1. [算法概述](#算法概述)
2. [数学基础](#数学基础)
3. [算法流程](#算法流程)
4. [核心代码分析](#核心代码分析)
5. [关键函数详解](#关键函数详解)
6. [参数详解](#参数详解)
7. [性能优化](#性能优化)
8. [应用场景](#应用场景)

---

## 算法概述

### 什么是UMAP？

UMAP (Uniform Manifold Approximation and Projection) 是一种非线性降维算法，由Leland McInnes和John Healy于2018年提出。它基于黎曼几何和代数拓扑的理论基础，能够在保持数据局部结构的同时，更好地保留全局结构。

### 核心思想

UMAP基于以下三个基本假设：

1. **数据均匀分布在黎曼流形上**
   - 数据点在流形上的分布相对均匀
   - 可以使用局部距离来近似全局结构

2. **黎曼度量是局部常量的**
   - 在局部邻域内，距离度量可以近似为常数
   - 这允许使用局部欧氏距离近似

3. **流形是局部连通的**
   - 每个数据点都与附近的点相连
   - 形成连通的拓扑结构

### 与t-SNE的对比

| 特性 | UMAP | t-SNE |
|------|------|-------|
| 理论基础 | 黎曼几何 + 代数拓扑 | 概率分布 |
| 全局结构 | 保留较好 | 保留较差 |
| 计算速度 | 快 | 慢 |
| 可扩展性 | 强 | 弱 |
| 新数据映射 | 支持 | 不支持 |
| 参数数量 | 较少 | 较多 |

---

## 数学基础

### 1. 模糊单纯复集 (Fuzzy Simplicial Set)

UMAP使用模糊单纯复集来表示数据的拓扑结构。

#### 单纯形 (Simplex)

- **0-单纯形**: 点
- **1-单纯形**: 线段（连接两个点）
- **2-单纯形**: 三角形
- **k-单纯形**: k+1个点的凸包

#### 模糊集合

在模糊单纯复集中，每个单纯形都有一个隶属度（membership strength），表示该单纯形存在的可能性。

### 2. 局部模糊单纯复集构建

对于每个数据点 $x_i$，构建局部模糊单纯复集：

#### 步骤1: 计算k近邻

找到每个点的k个最近邻居：

$$
N_k(x_i) = \{x_j : x_j \text{ 是 } x_i \text{ 的第 } k \text{ 个最近邻}\}
$$

#### 步骤2: 计算局部距离参数

对于每个点 $x_i$，计算两个关键参数：

- **$\rho_i$**: 到第一个最近邻的距离
  $$
  \rho_i = \min_{j \in N_k(x_i)} d(x_i, x_j)
  $$

- **$\sigma_i$**: 通过二分搜索找到的归一化参数，使得：
  $$
  \sum_{j \in N_k(x_i)} \exp\left(-\frac{\max(0, d(x_i, x_j) - \rho_i)}{\sigma_i}\right) = \log_2(k)
  $$

#### 步骤3: 计算隶属度强度

对于点对 $(x_i, x_j)$，计算隶属度：

$$
\mu_{i \to j} = \exp\left(-\frac{\max(0, d(x_i, x_j) - \rho_i)}{\sigma_i}\right)
$$

这表示从 $x_i$ 的角度看，与 $x_j$ 的连接强度。

### 3. 全局模糊单纯复集

#### 模糊并集操作

将所有局部模糊单纯复集合并为全局模糊单纯复集：

$$
\mu_{ij} = \mu_{i \to j} + \mu_{j \to i} - \mu_{i \to j} \cdot \mu_{j \to i}
$$

这使用了概率t-conorm（模糊并集）操作。

#### 对称化

确保图的对称性：

$$
\mu_{ij}^{sym} = \mu_{ji}^{sym} = \mu_{ij}
$$

### 4. 低维嵌入优化

#### 目标函数

UMAP的目标是找到低维嵌入 $Y = \{y_1, y_2, \ldots, y_n\}$，使得低维空间中的模糊单纯复集与高维空间中的尽可能相似。

定义高维空间中的概率：

$$
p_{ij} = \mu_{ij}
$$

低维空间中的概率：

$$
q_{ij} = (1 + a \|y_i - y_j\|^{2b})^{-1}
$$

其中 $a$ 和 $b$ 是通过 `min_dist` 和 `spread` 参数确定的。

#### 交叉熵损失函数

$$
\mathcal{L} = \sum_{i,j} \left[ p_{ij} \log\left(\frac{p_{ij}}{q_{ij}}\right) + (1-p_{ij}) \log\left(\frac{1-p_{ij}}{1-q_{ij}}\right) \right]
$$

简化后，使用随机梯度下降优化：

$$
\mathcal{L} = \sum_{(i,j) \in E} \log(q_{ij}) + \gamma \sum_{(i,k) \notin E} \log(1 - q_{ik})
$$

其中：
- $E$ 是边集（有连接的点对）
- $\gamma$ 是排斥强度参数
- 负采样用于计算第二项

---

## 算法流程

### 完整流程图

```
输入数据 X
    ↓
[1] 数据预处理
    ├─ 唯一化（可选）
    ├─ 稀疏矩阵处理
    └─ 参数验证
    ↓
[2] 构建k近邻图
    ├─ 使用NNDescent近似算法
    └─ 或使用预计算的距离矩阵
    ↓
[3] 构建模糊单纯复集
    ├─ 计算局部距离参数 (ρ, σ)
    ├─ 计算隶属度强度
    └─ 对称化图
    ↓
[4] 初始化低维嵌入
    ├─ 谱嵌入（默认）
    ├─ PCA初始化
    └─ 随机初始化
    ↓
[5] 优化低维嵌入
    ├─ 随机梯度下降
    ├─ 负采样
    └─ 迭代优化
    ↓
输出嵌入 Y
```

### 详细步骤说明

#### 步骤1: 数据预处理

**代码位置**: [umap_.py:2339-2476](file:///c:/deimage/umap/umap/umap_.py#L2339-L2476)

```python
def fit(self, X, y=None, ensure_all_finite=True, **kwargs):
    # 数据验证
    X = check_array(X, dtype=np.float32, accept_sparse="csr")
    
    # 参数初始化
    if self.a is None or self.b is None:
        self._a, self._b = find_ab_params(self.spread, self.min_dist)
    
    # 数据唯一化（可选）
    if self.unique:
        index, inverse, counts = np.unique(X, return_index=True, 
                                           return_inverse=True,
                                           return_counts=True, axis=0)
```

**关键操作**:
- 数据类型转换和验证
- 参数计算（a, b参数）
- 数据去重（可选）

#### 步骤2: 构建k近邻图

**代码位置**: [umap_.py:257-349](file:///c:/deimage/umap/umap/umap_.py#L257-L349)

```python
def nearest_neighbors(X, n_neighbors, metric, metric_kwds, angular, 
                     random_state, low_memory=True, use_pynndescent=True):
    # 使用NNDescent近似算法
    knn_search_index = NNDescent(
        X,
        n_neighbors=n_neighbors,
        metric=metric,
        metric_kwds=metric_kwds,
        random_state=random_state,
        n_trees=n_trees,
        n_iters=n_iters,
    )
    knn_indices, knn_dists = knn_search_index.neighbor_graph
    return knn_indices, knn_dists, knn_search_index
```

**算法特点**:
- 使用NNDescent近似算法，复杂度接近O(n log n)
- 支持多种距离度量
- 可以使用预计算的距离矩阵

#### 步骤3: 构建模糊单纯复集

**代码位置**: [umap_.py:442-617](file:///c:/deimage/umap/umap/umap_.py#L442-L617)

```python
def fuzzy_simplicial_set(X, n_neighbors, random_state, metric, ...):
    # 计算k近邻
    knn_indices, knn_dists, _ = nearest_neighbors(X, n_neighbors, metric, ...)
    
    # 计算局部距离参数
    sigmas, rhos = smooth_knn_dist(knn_dists, float(n_neighbors), ...)
    
    # 计算隶属度强度
    rows, cols, vals, dists = compute_membership_strengths(
        knn_indices, knn_dists, sigmas, rhos, return_dists
    )
    
    # 构建稀疏矩阵
    result = scipy.sparse.coo_matrix((vals, (rows, cols)), 
                                     shape=(X.shape[0], X.shape[0]))
    
    # 对称化
    transpose = result.transpose()
    prod_matrix = result.multiply(transpose)
    result = set_op_mix_ratio * (result + transpose - prod_matrix) + \
             (1.0 - set_op_mix_ratio) * prod_matrix
    
    return result, sigmas, rhos
```

**关键函数**:

1. **smooth_knn_dist** ([umap_.py:153-254](file:///c:/deimage/umap/umap/umap_.py#L153-L254))
   - 使用二分搜索找到合适的 $\sigma_i$
   - 确保每个点的有效邻居数为k

2. **compute_membership_strengths** ([umap_.py:361-439](file:///c:/deimage/umap/umap/umap_.py#L361-L439))
   - 计算每条边的隶属度
   - 构建稀疏邻接矩阵

#### 步骤4: 初始化低维嵌入

**代码位置**: [umap_.py:1095-1144](file:///c:/deimage/umap/umap/umap_.py#L1095-L1144)

```python
# 谱嵌入初始化（默认）
if init == "spectral":
    embedding = spectral_layout(data, graph, n_components, random_state, 
                                metric=metric, metric_kwds=metric_kwds)
    embedding = noisy_scale_coords(embedding, random_state, 
                                   max_coord=10, noise=0.0001)

# PCA初始化
elif init == "pca":
    pca = PCA(n_components=n_components, random_state=random_state)
    embedding = pca.fit_transform(data).astype(np.float32)

# 随机初始化
elif init == "random":
    embedding = random_state.uniform(low=-10.0, high=10.0, 
                                     size=(graph.shape[0], n_components))
```

**初始化方法**:
- **谱嵌入**: 使用拉普拉斯矩阵的特征向量
- **PCA**: 主成分分析
- **随机**: 均匀随机分布

#### 步骤5: 优化低维嵌入

**代码位置**: [layouts.py:63-187](file:///c:/deimage/umap/umap/layouts.py#L63-L187)

```python
def _optimize_layout_euclidean_single_epoch(...):
    for i in numba.prange(epochs_per_sample.shape[0]):
        if epoch_of_next_sample[i] <= n:
            j = head[i]
            k = tail[i]
            
            current = head_embedding[j]
            other = tail_embedding[k]
            
            # 计算距离
            dist_squared = rdist(current, other)
            
            # 计算梯度
            if dist_squared > 0.0:
                grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                grad_coeff /= a * pow(dist_squared, b) + 1.0
            else:
                grad_coeff = 0.0
            
            # 更新位置
            for d in range(dim):
                grad_d = clip(grad_coeff * (current[d] - other[d]))
                current[d] += grad_d * alpha
                if move_other:
                    other[d] += -grad_d * alpha
            
            # 负采样
            for p in range(n_neg_samples):
                k = tau_rand_int(rng_state_per_sample[j]) % n_vertices
                other = tail_embedding[k]
                dist_squared = rdist(current, other)
                
                # 计算排斥梯度
                if dist_squared > 0.0:
                    grad_coeff = 2.0 * gamma * b
                    grad_coeff /= (0.001 + dist_squared) * \
                                  (a * pow(dist_squared, b) + 1)
                
                # 更新位置
                for d in range(dim):
                    if grad_coeff > 0.0:
                        grad_d = clip(grad_coeff * (current[d] - other[d]))
                        current[d] += grad_d * alpha
```

**优化策略**:
- **随机梯度下降**: 每次迭代只处理一部分样本
- **负采样**: 随机选择不相连的点对作为负样本
- **学习率衰减**: 随着迭代逐渐降低学习率

---

## 核心代码分析

### 主要类: UMAP

**位置**: [umap_.py:1411](file:///c:/deimage/umap/umap/umap_.py#L1411)

```python
class UMAP(BaseEstimator, ClassNamePrefixFeaturesOutMixin):
    """Uniform Manifold Approximation and Projection
    
    Finds a low dimensional embedding of the data that approximates
    an underlying manifold.
    """
```

UMAP类继承自scikit-learn的`BaseEstimator`，提供了标准的fit/transform接口。

### 核心属性

```python
# 主要参数
n_neighbors: int = 15          # 邻居数量
n_components: int = 2          # 输出维度
metric: str = 'euclidean'      # 距离度量
n_epochs: int = None           # 训练轮数
learning_rate: float = 1.0     # 学习率
init: str = 'spectral'         # 初始化方法
min_dist: float = 0.1          # 最小距离
spread: float = 1.0            # 展布范围

# 输出属性
embedding_: array              # 最终嵌入结果
graph_: sparse matrix          # 模糊单纯复集图
```

### 主要方法

#### 1. fit(X, y=None)

**功能**: 训练UMAP模型

**代码流程**:
```python
def fit(self, X, y=None):
    # 1. 数据预处理
    X = check_array(X, dtype=np.float32, accept_sparse="csr")
    
    # 2. 计算参数
    self._a, self._b = find_ab_params(self.spread, self.min_dist)
    
    # 3. 构建模糊单纯复集
    self.graph_, self._sigmas, self._rhos = fuzzy_simplicial_set(...)
    
    # 4. 初始化嵌入
    embedding = spectral_layout(...)
    
    # 5. 优化嵌入
    self.embedding_, aux_data = simplicial_set_embedding(...)
    
    return self
```

#### 2. transform(X)

**功能**: 将新数据映射到已有嵌入空间

**代码流程**:
```python
def transform(self, X):
    # 1. 找到新数据的k近邻
    knn_indices, knn_dists, _ = nearest_neighbors(X, ...)
    
    # 2. 计算隶属度
    rows, cols, vals, dists = compute_membership_strengths(...)
    
    # 3. 初始化新点位置
    embedding = init_transform(indices, weights, self.embedding_)
    
    # 4. 优化新点位置
    embedding = optimize_layout_euclidean(embedding, ...)
    
    return embedding
```

#### 3. fit_transform(X, y=None)

**功能**: 训练模型并返回嵌入

```python
def fit_transform(self, X, y=None):
    self.fit(X, y)
    return self.embedding_
```

---

## 关键函数详解

### 1. smooth_knn_dist()

**位置**: [umap_.py:153-254](file:///c:/deimage/umap/umap/umap_.py#L153-L254)

**功能**: 计算每个点的局部距离参数 $\sigma_i$ 和 $\rho_i$

**算法**: 二分搜索

```python
@numba.njit(parallel=True)
def smooth_knn_dist(distances, k, n_iter=64, local_connectivity=1.0, bandwidth=1.0):
    """
    计算连续版本的k近邻距离
    
    参数:
        distances: k近邻距离矩阵 (n_samples, n_neighbors)
        k: 目标邻居数量
        n_iter: 二分搜索最大迭代次数
        local_connectivity: 局部连通性参数
        bandwidth: 带宽参数
    
    返回:
        result: σ值数组
        rho: ρ值数组
    """
    target = np.log2(k) * bandwidth
    rho = np.zeros(distances.shape[0], dtype=np.float32)
    result = np.zeros(distances.shape[0], dtype=np.float32)
    
    for i in numba.prange(distances.shape[0]):
        # 计算ρ_i（到第一个非零距离邻居的距离）
        ith_distances = distances[i]
        non_zero_dists = ith_distances[ith_distances > 0.0]
        if non_zero_dists.shape[0] >= local_connectivity:
            index = int(np.floor(local_connectivity))
            interpolation = local_connectivity - index
            if index > 0:
                rho[i] = non_zero_dists[index - 1]
                if interpolation > SMOOTH_K_TOLERANCE:
                    rho[i] += interpolation * (
                        non_zero_dists[index] - non_zero_dists[index - 1]
                    )
            else:
                rho[i] = interpolation * non_zero_dists[0]
        
        # 二分搜索找到合适的σ_i
        lo = 0.0
        hi = NPY_FLOATMAX
        mid = 1.0
        
        for n in range(n_iter):
            psum = 0.0
            for j in range(1, distances.shape[1]):
                d = distances[i, j] - rho[i]
                if d > 0:
                    psum += np.exp(-(d / mid))
                else:
                    psum += 1.0
            
            # 检查是否收敛
            if np.fabs(psum - target) < SMOOTH_K_TOLERANCE:
                break
            
            # 更新搜索范围
            if psum > target:
                hi = mid
                mid = (lo + hi) / 2.0
            else:
                lo = mid
                if hi >= NPY_FLOATMAX:
                    mid *= 2
                else:
                    mid = (lo + hi) / 2.0
        
        result[i] = mid
    
    return result, rho
```

**数学原理**:

目标是找到 $\sigma_i$ 使得：

$$
\sum_{j \in N_k(x_i)} \exp\left(-\frac{\max(0, d(x_i, x_j) - \rho_i)}{\sigma_i}\right) = \log_2(k)
$$

这确保每个点有k个"有效邻居"。

### 2. compute_membership_strengths()

**位置**: [umap_.py:361-439](file:///c:/deimage/umap/umap/umap_.py#L361-L439)

**功能**: 计算模糊单纯复集的隶属度强度

```python
@numba.njit(parallel=True)
def compute_membership_strengths(knn_indices, knn_dists, sigmas, rhos, 
                                 return_dists=False, bipartite=False):
    """
    构建模糊单纯复集的隶属度强度
    
    参数:
        knn_indices: k近邻索引
        knn_dists: k近邻距离
        sigmas: σ值数组
        rhos: ρ值数组
        return_dists: 是否返回距离
        bipartite: 是否为二部图
    
    返回:
        rows, cols, vals: COO格式的稀疏矩阵数据
        dists: 距离数组（可选）
    """
    n_samples = knn_indices.shape[0]
    n_neighbors = knn_indices.shape[1]
    
    rows = np.zeros(knn_indices.size, dtype=np.int32)
    cols = np.zeros(knn_indices.size, dtype=np.int32)
    vals = np.zeros(knn_indices.size, dtype=np.float32)
    
    for i in range(n_samples):
        for j in range(n_neighbors):
            if knn_indices[i, j] == -1:
                continue
            
            # 计算隶属度
            if knn_dists[i, j] - rhos[i] <= 0.0 or sigmas[i] == 0.0:
                val = 1.0
            else:
                val = np.exp(-((knn_dists[i, j] - rhos[i]) / (sigmas[i])))
            
            rows[i * n_neighbors + j] = i
            cols[i * n_neighbors + j] = knn_indices[i, j]
            vals[i * n_neighbors + j] = val
    
    return rows, cols, vals, dists
```

**数学公式**:

$$
\mu_{i \to j} = \begin{cases}
1 & \text{if } d(x_i, x_j) \leq \rho_i \\
\exp\left(-\frac{d(x_i, x_j) - \rho_i}{\sigma_i}\right) & \text{otherwise}
\end{cases}
$$

### 3. fuzzy_simplicial_set()

**位置**: [umap_.py:442-617](file:///c:/deimage/umap/umap/umap_.py#L442-L617)

**功能**: 构建全局模糊单纯复集

```python
def fuzzy_simplicial_set(X, n_neighbors, random_state, metric, 
                         metric_kwds={}, knn_indices=None, knn_dists=None,
                         angular=False, set_op_mix_ratio=1.0, 
                         local_connectivity=1.0, apply_set_operations=True,
                         verbose=False, return_dists=None):
    """
    构建模糊单纯复集
    
    参数:
        X: 输入数据
        n_neighbors: 邻居数量
        random_state: 随机状态
        metric: 距离度量
        set_op_mix_ratio: 集合操作混合比例
        local_connectivity: 局部连通性
    
    返回:
        result: 模糊单纯复集（稀疏矩阵）
        sigmas: σ值数组
        rhos: ρ值数组
    """
    # 1. 计算k近邻
    if knn_indices is None or knn_dists is None:
        knn_indices, knn_dists, _ = nearest_neighbors(
            X, n_neighbors, metric, metric_kwds, angular, random_state
        )
    
    # 2. 计算局部距离参数
    sigmas, rhos = smooth_knn_dist(
        knn_dists, float(n_neighbors), 
        local_connectivity=float(local_connectivity)
    )
    
    # 3. 计算隶属度强度
    rows, cols, vals, dists = compute_membership_strengths(
        knn_indices, knn_dists, sigmas, rhos, return_dists
    )
    
    # 4. 构建稀疏矩阵
    result = scipy.sparse.coo_matrix(
        (vals, (rows, cols)), shape=(X.shape[0], X.shape[0])
    )
    result.eliminate_zeros()
    
    # 5. 对称化（模糊并集）
    if apply_set_operations:
        transpose = result.transpose()
        prod_matrix = result.multiply(transpose)
        
        # 混合并集和交集操作
        result = (
            set_op_mix_ratio * (result + transpose - prod_matrix)
            + (1.0 - set_op_mix_ratio) * prod_matrix
        )
    
    result.eliminate_zeros()
    
    return result, sigmas, rhos, dists
```

**对称化操作**:

使用模糊并集操作：

$$
\mu_{ij} = \mu_{i \to j} + \mu_{j \to i} - \mu_{i \to j} \cdot \mu_{j \to i}
$$

当 `set_op_mix_ratio` 在 (0, 1) 之间时，混合并集和交集操作：

$$
\mu_{ij} = \alpha \cdot \mu_{union} + (1-\alpha) \cdot \mu_{intersection}
$$

### 4. optimize_layout_euclidean()

**位置**: [layouts.py:63-187](file:///c:/deimage/umap/umap/layouts.py#L63-L187)

**功能**: 优化低维嵌入

```python
def _optimize_layout_euclidean_single_epoch(
    head_embedding, tail_embedding, head, tail, n_vertices,
    epochs_per_sample, a, b, rng_state_per_sample, gamma, dim,
    move_other, alpha, epochs_per_negative_sample,
    epoch_of_next_negative_sample, epoch_of_next_sample, n
):
    """
    单轮优化的核心函数
    
    参数:
        head_embedding: 头节点嵌入
        tail_embedding: 尾节点嵌入
        head, tail: 边的端点索引
        n_vertices: 顶点数
        epochs_per_sample: 每个样本的采样频率
        a, b: 低维距离函数参数
        gamma: 排斥强度
        alpha: 学习率
    """
    for i in numba.prange(epochs_per_sample.shape[0]):
        if epoch_of_next_sample[i] <= n:
            j = head[i]
            k = tail[i]
            
            current = head_embedding[j]
            other = tail_embedding[k]
            
            # 计算平方欧氏距离
            dist_squared = rdist(current, other)
            
            # 计算吸引力梯度
            if dist_squared > 0.0:
                grad_coeff = -2.0 * a * b * pow(dist_squared, b - 1.0)
                grad_coeff /= a * pow(dist_squared, b) + 1.0
            else:
                grad_coeff = 0.0
            
            # 应用梯度更新
            for d in range(dim):
                grad_d = clip(grad_coeff * (current[d] - other[d]))
                current[d] += grad_d * alpha
                if move_other:
                    other[d] += -grad_d * alpha
            
            epoch_of_next_sample[i] += epochs_per_sample[i]
            
            # 负采样：随机选择不相连的点
            n_neg_samples = int(
                (n - epoch_of_next_negative_sample[i]) / 
                epochs_per_negative_sample[i]
            )
            
            for p in range(n_neg_samples):
                k = tau_rand_int(rng_state_per_sample[j]) % n_vertices
                other = tail_embedding[k]
                dist_squared = rdist(current, other)
                
                # 计算排斥力梯度
                if dist_squared > 0.0:
                    grad_coeff = 2.0 * gamma * b
                    grad_coeff /= (0.001 + dist_squared) * \
                                  (a * pow(dist_squared, b) + 1)
                elif j == k:
                    continue
                else:
                    grad_coeff = 0.0
                
                # 应用排斥梯度
                for d in range(dim):
                    if grad_coeff > 0.0:
                        grad_d = clip(grad_coeff * (current[d] - other[d]))
                        current[d] += grad_d * alpha
                
                epoch_of_next_negative_sample[i] += (
                    n_neg_samples * epochs_per_negative_sample[i]
                )
```

**梯度计算**:

吸引力梯度（正样本）：

$$
\frac{\partial \mathcal{L}_{attract}}{\partial y_i} = \frac{-2ab\|y_i - y_j\|^{2(b-1)}}{a\|y_i - y_j\|^{2b} + 1} (y_i - y_j)
$$

排斥力梯度（负样本）：

$$
\frac{\partial \mathcal{L}_{repel}}{\partial y_i} = \frac{2\gamma b}{(0.001 + \|y_i - y_k\|^2)(a\|y_i - y_k\|^{2b} + 1)} (y_i - y_k)
$$

### 5. find_ab_params()

**位置**: [umap_.py:1393](file:///c:/deimage/umap/umap/umap_.py#L1393)

**功能**: 根据min_dist和spread参数计算a和b参数

```python
def find_ab_params(spread, min_dist):
    """
    拟合低维距离函数的参数a和b
    
    参数:
        spread: 展布范围
        min_dist: 最小距离
    
    返回:
        a, b: 距离函数参数
    """
    # 定义目标函数
    def curve(x, a, b):
        return 1.0 / (1.0 + a * x ** (2 * b))
    
    # 生成训练数据
    xv = np.linspace(0, spread * 3, 300)
    yv = np.zeros(xv.shape)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    
    # 曲线拟合
    params, cov = curve_fit(curve, xv, yv)
    
    return params[0], params[1]
```

**数学原理**:

低维空间中的距离函数：

$$
q_{ij} = \frac{1}{1 + a \|y_i - y_j\|^{2b}}
$$

参数a和b通过拟合以下分段函数得到：

$$
f(d) = \begin{cases}
1 & \text{if } d < \text{min\_dist} \\
\exp\left(-\frac{d - \text{min\_dist}}{\text{spread}}\right) & \text{otherwise}
\end{cases}
$$

---

## 参数详解

### 核心参数

#### n_neighbors (默认: 15)

**作用**: 控制局部邻域大小

**影响**:
- 较小的值（5-15）：保留更多局部结构，适合发现细粒度特征
- 较大的值（15-50）：保留更多全局结构，适合理解整体分布
- 过大：可能导致流形结构模糊
- 过小：可能导致噪声敏感

**选择建议**:
```python
# 小数据集，关注局部结构
umap_small = UMAP(n_neighbors=5)

# 中等数据集，平衡局部和全局
umap_medium = UMAP(n_neighbors=15)

# 大数据集，关注全局结构
umap_large = UMAP(n_neighbors=50)
```

#### min_dist (默认: 0.1)

**作用**: 控制嵌入点的紧密程度

**影响**:
- 较小的值（0.001-0.1）：点更紧密，聚类更明显
- 较大的值（0.1-0.5）：点更分散，分布更均匀

**选择建议**:
```python
# 紧密聚类
umap_tight = UMAP(min_dist=0.001)

# 均匀分布
umap_spread = UMAP(min_dist=0.5)
```

#### metric (默认: 'euclidean')

**作用**: 距离度量方法

**支持的距离**:
- 欧氏距离: 'euclidean'
- 曼哈顿距离: 'manhattan'
- 余弦距离: 'cosine'
- 相关距离: 'correlation'
- 汉明距离: 'hamming'
- 雅卡尔距离: 'jaccard'
- 等等...

**选择建议**:
```python
# 文本数据（词向量）
umap_text = UMAP(metric='cosine')

# 图像数据
umap_image = UMAP(metric='euclidean')

# 分类数据
umap_categorical = UMAP(metric='hamming')
```

#### n_components (默认: 2)

**作用**: 输出维度

**选择建议**:
- 2维或3维：可视化
- 更高维度：作为预处理步骤

```python
# 可视化
umap_viz = UMAP(n_components=2)

# 3D可视化
umap_3d = UMAP(n_components=3)

# 特征提取
umap_feat = UMAP(n_components=10)
```

#### init (默认: 'spectral')

**作用**: 初始化方法

**选项**:
- 'spectral': 谱嵌入（推荐）
- 'random': 随机初始化
- 'pca': PCA初始化
- 自定义数组

**选择建议**:
```python
# 默认，通常效果最好
umap_default = UMAP(init='spectral')

# 大数据集，谱嵌入太慢
umap_fast = UMAP(init='random')

# 数据线性可分
umap_pca = UMAP(init='pca')
```

### 高级参数

#### set_op_mix_ratio (默认: 1.0)

**作用**: 控制模糊集合操作的混合比例

- 1.0: 纯模糊并集（默认）
- 0.0: 纯模糊交集
- 中间值: 混合操作

#### local_connectivity (默认: 1.0)

**作用**: 局部连通性假设

- 控制每个点至少与多少个邻居完全连接
- 通常不需要调整

#### repulsion_strength (默认: 1.0)

**作用**: 控制排斥力强度

- 较大的值：点更分散
- 较小的值：点更紧密

#### negative_sample_rate (默认: 5)

**作用**: 每个正样本对应的负样本数量

- 较大的值：更准确但更慢
- 较小的值：更快但可能不准确

---

## 性能优化

### 1. 使用Numba JIT编译

UMAP使用Numba进行即时编译，大幅提升性能：

```python
@numba.njit(parallel=True)
def smooth_knn_dist(distances, k, ...):
    # 并行计算
    for i in numba.prange(distances.shape[0]):
        # ...
```

**优化效果**: 10-100倍加速

### 2. 近似最近邻搜索

使用NNDescent算法替代精确k近邻：

```python
knn_search_index = NNDescent(
    X,
    n_neighbors=n_neighbors,
    metric=metric,
    n_trees=min(64, 5 + int(round((X.shape[0]) ** 0.5 / 20.0))),
    n_iters=max(5, int(round(np.log2(X.shape[0])))),
)
```

**复杂度**: O(n log n) vs O(n²)

### 3. 稀疏矩阵优化

使用稀疏矩阵存储模糊单纯复集：

```python
result = scipy.sparse.coo_matrix(
    (vals, (rows, cols)), shape=(X.shape[0], X.shape[0])
)
```

**内存节省**: 对于n个样本，从O(n²)降到O(nk)

### 4. 负采样策略

在优化过程中使用负采样，避免计算所有点对：

```python
for p in range(n_neg_samples):
    k = tau_rand_int(rng_state_per_sample[j]) % n_vertices
    # 只计算随机采样的负样本
```

**复杂度**: 从O(n²)降到O(nk)

### 5. 批处理优化

对于大数据集，使用批处理：

```python
# 低内存模式
umap_low_mem = UMAP(low_memory=True)

# 并行计算
umap_parallel = UMAP(n_jobs=-1)
```

---

## 应用场景

### 1. 数据可视化

```python
import umap
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

# 加载数据
digits = load_digits()

# UMAP降维
embedding = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean').fit_transform(digits.data)

# 可视化
plt.scatter(embedding[:, 0], embedding[:, 1], c=digits.target, cmap='Spectral', s=5)
plt.colorbar(boundaries=np.arange(11)-0.5).set_ticks(np.arange(10))
plt.title('UMAP projection of Digits dataset')
plt.show()
```

### 2. 特征提取

```python
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# 创建管道
pipeline = Pipeline([
    ('umap', umap.UMAP(n_components=10)),
    ('classifier', RandomForestClassifier())
])

# 训练
pipeline.fit(X_train, y_train)

# 预测
y_pred = pipeline.predict(X_test)
```

### 3. 聚类预处理

```python
import umap
from sklearn.cluster import DBSCAN

# UMAP降维
reducer = umap.UMAP(n_components=2, min_dist=0.0)
embedding = reducer.fit_transform(data)

# DBSCAN聚类
clustering = DBSCAN(eps=0.5, min_samples=5).fit(embedding)
```

### 4. 异常检测

```python
import umap
import numpy as np

# 训练UMAP
reducer = umap.UMAP(n_neighbors=15)
embedding = reducer.fit_transform(data)

# 计算重构误差
def reconstruction_error(X, embedding, reducer):
    # 使用k近邻重建
    errors = []
    for i in range(len(X)):
        neighbors = reducer.graph_[i].indices
        weights = reducer.graph_[i].data
        reconstructed = np.average(embedding[neighbors], axis=0, weights=weights)
        errors.append(np.linalg.norm(embedding[i] - reconstructed))
    return np.array(errors)

errors = reconstruction_error(data, embedding, reducer)
anomalies = data[errors > np.percentile(errors, 95)]
```

### 5. 文本可视化

```python
import umap
from sklearn.feature_extraction.text import TfidfVectorizer

# 文本向量化
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(documents)

# UMAP降维（使用余弦距离）
embedding = umap.UMAP(n_neighbors=15, metric='cosine').fit_transform(X)

# 可视化
plt.scatter(embedding[:, 0], embedding[:, 1], alpha=0.5)
plt.title('Document Embedding')
plt.show()
```

### 6. 图像数据

```python
import umap
from sklearn.datasets import fetch_openml

# 加载MNIST
mnist = fetch_openml('mnist_784', version=1)
X = mnist.data / 255.0

# UMAP降维
embedding = umap.UMAP(n_neighbors=10, min_dist=0.001).fit_transform(X)

# 可视化
plt.scatter(embedding[:, 0], embedding[:, 1], c=mnist.target.astype(int), 
            cmap='Spectral', s=0.5)
plt.colorbar()
plt.title('UMAP projection of MNIST')
plt.show()
```

---

## 总结

UMAP是一个强大的降维算法，具有以下特点：

### 优势

1. **速度快**: 使用近似算法和优化技术，比t-SNE快得多
2. **可扩展**: 可以处理大规模数据集
3. **保留全局结构**: 比t-SNE更好地保留数据的全局结构
4. **理论基础**: 基于坚实的数学理论（黎曼几何和代数拓扑）
5. **灵活性**: 支持多种距离度量和参数配置
6. **可扩展性**: 支持transform新数据

### 核心算法步骤

1. **构建k近邻图**: 使用近似最近邻算法
2. **构建模糊单纯复集**: 计算局部距离参数和隶属度
3. **对称化**: 使用模糊集合操作合并局部图
4. **初始化**: 谱嵌入或其他方法
5. **优化**: 使用随机梯度下降和负采样

### 关键代码文件

- [umap_.py](file:///c:/deimage/umap/umap/umap_.py): 核心算法实现
- [layouts.py](file:///c:/deimage/umap/umap/layouts.py): 优化算法
- [distances.py](file:///c:/deimage/umap/umap/distances.py): 距离度量
- [spectral.py](file:///c:/deimage/umap/umap/spectral.py): 谱嵌入

### 最佳实践

1. **参数选择**:
   - n_neighbors: 15-50（根据数据规模）
   - min_dist: 0.1（默认即可）
   - metric: 根据数据类型选择

2. **性能优化**:
   - 使用low_memory=True处理大数据
   - 使用n_jobs=-1并行计算
   - 考虑先降采样再UMAP

3. **结果解释**:
   - 局部结构比全局结构更可靠
   - 距离不保持绝对值，只保持相对关系
   - 聚类大小不反映原始数据的密度

---

**文档版本**: 1.0  
**最后更新**: 2026-04-11  
**作者**: UMAP项目分析

## 参考资料

1. McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv preprint arXiv:1802.03426.

2. UMAP官方文档: https://umap-learn.readthedocs.io/

3. UMAP GitHub仓库: https://github.com/lmcinnes/umap

4. Healy, J., & McInnes, L. (2024). Uniform manifold approximation and projection. Nature Reviews Methods Primers, 4(1), 82.
