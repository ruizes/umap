# UMAP MNIST 数据集测试代码整理

## 目录

1. [官方示例代码](#1-官方示例代码)
2. [项目测试代码](#2-项目测试代码)
3. [代码分类整理](#3-代码分类整理)

---

## 1. 官方示例代码

### 1.1 基础MNIST降维示例

**文件位置**: [examples/plot_mnist_example.py](file:///c:/deimage/umap/examples/plot_mnist_example.py)

```python
"""
UMAP on the MNIST Digits dataset
--------------------------------

A simple example demonstrating how to use UMAP on a larger
dataset such as MNIST. We first pull the MNIST dataset and
then use UMAP to reduce it to only 2-dimensions for
easy visualisation.
"""

import umap
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(context="paper", style="white")

# 加载MNIST数据集
mnist = fetch_openml("mnist_784", version=1)

# 创建UMAP模型并降维
reducer = umap.UMAP(random_state=42)
embedding = reducer.fit_transform(mnist.data)

# 可视化
fig, ax = plt.subplots(figsize=(12, 10))
color = mnist.target.astype(int)
plt.scatter(embedding[:, 0], embedding[:, 1], c=color, cmap="Spectral", s=0.1)
plt.setp(ax, xticks=[], yticks=[])
plt.title("MNIST data embedded into two dimensions by UMAP", fontsize=18)
plt.show()
```

### 1.2 MNIST新数据转换示例

**文件位置**: [examples/mnist_transform_new_data.py](file:///c:/deimage/umap/examples/mnist_transform_new_data.py)

```python
"""
UMAP on the MNIST Digits dataset
--------------------------------

Demonstrates how to use transform() on new data after fitting.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import umap

sns.set(context="paper", style="white")

# 加载MNIST数据集
mnist = fetch_openml("mnist_784", version=1)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    mnist.data, mnist.target, stratify=mnist.target, random_state=42
)

# 在训练集上拟合UMAP
reducer = umap.UMAP(random_state=42)
embedding_train = reducer.fit_transform(X_train)

# 转换测试集
embedding_test = reducer.transform(X_test)

# 可视化对比
fig, ax = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12, 10))
ax[0].scatter(
    embedding_train[:, 0], embedding_train[:, 1], c=y_train, cmap="Spectral"
)
ax[1].scatter(
    embedding_test[:, 0], embedding_test[:, 1], c=y_test, cmap="Spectral"
)
plt.setp(ax[0], xticks=[], yticks=[])
plt.setp(ax[1], xticks=[], yticks=[])
plt.suptitle("MNIST data embedded into two dimensions by UMAP", fontsize=18)
ax[0].set_title("Training Set", fontsize=12)
ax[1].set_title("Test Set", fontsize=12)
plt.show()
```

---

## 2. 项目测试代码

### 2.1 kNN分类准确性测试（UMAP论文评估方法）

**文件位置**: [tests_our/test_mnist.py](file:///c:/deimage/umap/tests_our/test_mnist.py)

这是按照UMAP论文方法实现的完整测试脚本，通过在降维后的空间训练kNN分类器来评估降维质量。

#### 核心功能

```python
class UMAPMNISTTester:
    """UMAP MNIST Test Class - Using kNN classifier"""
    
    def load_mnist(self, n_samples=None, random_state=42, test_size=0.2):
        """Load MNIST dataset and split into train/test"""
        mnist = fetch_openml('mnist_784', version=1, parser='auto', as_frame=False)
        X = mnist.data.astype(np.float32)
        y = mnist.target.astype(int)
        
        if n_samples and n_samples < len(X):
            np.random.seed(random_state)
            indices = np.random.choice(len(X), n_samples, replace=False)
            X = X[indices]
            y = y[indices]
        
        X = X / 255.0
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def evaluate_method(self, X_train, X_test, y_train, y_test, method_name, 
                        embedding_func, knn_k=100):
        """Evaluate a dimensionality reduction method with kNN classifier"""
        
        # 降维
        emb_train, emb_test = embedding_func(X_train, X_test)
        
        # 训练kNN分类器
        knn = KNeighborsClassifier(n_neighbors=knn_k, n_jobs=-1)
        knn.fit(emb_train, y_train)
        
        # 预测并计算准确率
        y_pred = knn.predict(emb_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        return {
            'method_name': method_name,
            'accuracy': accuracy,
            'f1_score': f1
        }
```

#### 测试配置

```python
# 测试的降维方法
methods = [
    "Baseline (784D)",     # 原始空间
    "PCA-2D",              # PCA降维到2维
    "PCA-10D",             # PCA降维到10维
    "PCA-50D",             # PCA降维到50维
    "UMAP-2D (n_neighbors=15)",
    "UMAP-2D (n_neighbors=50)",
    "UMAP-10D",
    "UMAP-30D",
    "UMAP-50D",
]

# kNN参数
knn_k = 100  # UMAP论文中使用k=100
```

#### 运行方式

```bash
C:\Users\srz\miniconda3\envs\umap-py310\python.exe tests_our\test_mnist.py
```

### 2.2 SemanticUMAP测试

**文件位置**: [tests_our/test_semantic_umap_full.py](file:///c:/deimage/umap/tests_our/test_semantic_umap_full.py)

对比标准UMAP和改进的SemanticUMAP在MNIST数据集上的效果。

```python
def load_mnist_subset(n_samples=1000, random_state=42):
    """加载MNIST数据集子集"""
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X, y = mnist.data, mnist.target.astype(int)
    
    np.random.seed(random_state)
    indices = np.random.choice(len(X), n_samples, replace=False)
    X_subset = X[indices]
    y_subset = y[indices]
    
    X_subset = X_subset / 255.0
    
    return X_subset, y_subset

def test_standard_umap(X, y, n_neighbors=15, min_dist=0.1):
    """测试标准UMAP"""
    umap_model = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric='euclidean',
        random_state=42
    )
    embedding = umap_model.fit_transform(X)
    return embedding

def test_semantic_umap_with_features(X, y, n_neighbors=15, min_dist=0.1):
    """测试SemanticUMAP（使用多尺度k-NN图融合）"""
    from umap.semantic.multiscale_knn import MultiScaleKNNBuilder
    from umap.semantic.feature_preprocessor import FeaturePreprocessor
    
    # 特征预处理
    preprocessor = FeaturePreprocessor(normalize=True, denoise=False)
    processed_features = preprocessor.fit_transform(X)
    
    # 构建多尺度k-NN图
    knn_builder = MultiScaleKNNBuilder(
        k_local=5, k_balance=15, k_global=50,
        metric='euclidean', verbose=True
    )
    multiscale_knn = knn_builder.build_multiscale_knn(processed_features)
    
    # 融合多尺度图
    fused_indices, fused_distances = knn_builder.fuse_multiscale_graphs(
        n_samples=processed_features.shape[0],
        target_k=n_neighbors
    )
    
    # 使用融合图进行UMAP降维
    umap_model = UMAP(
        n_components=2, n_neighbors=n_neighbors,
        precomputed_knn=(fused_indices, fused_distances, None)
    )
    embedding = umap_model.fit_transform(processed_features)
    
    return embedding
```

---

## 3. 代码分类整理

### 3.1 数据加载

```python
# 方法1: 直接加载完整数据集
from sklearn.datasets import fetch_openml
mnist = fetch_openml("mnist_784", version=1)
X = mnist.data
y = mnist.target.astype(int)

# 方法2: 加载并采样
def load_mnist_subset(n_samples=10000, random_state=42):
    mnist = fetch_openml('mnist_784', version=1, parser='auto', as_frame=False)
    X = mnist.data.astype(np.float32)
    y = mnist.target.astype(int)
    
    if n_samples and n_samples < len(X):
        np.random.seed(random_state)
        indices = np.random.choice(len(X), n_samples, replace=False)
        X = X[indices]
        y = y[indices]
    
    X = X / 255.0  # 归一化
    return X, y

# 方法3: 加载并划分训练/测试集
def load_mnist_with_split(n_samples=10000, test_size=0.2, random_state=42):
    X, y = load_mnist_subset(n_samples, random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test
```

### 3.2 UMAP降维

```python
# 基础降维
import umap
reducer = umap.UMAP(random_state=42)
embedding = reducer.fit_transform(X)

# 自定义参数降维
reducer = umap.UMAP(
    n_neighbors=15,      # 邻居数
    min_dist=0.1,        # 最小距离
    n_components=2,      # 目标维度
    metric='euclidean',  # 距离度量
    random_state=42
)
embedding = reducer.fit_transform(X)

# 训练/测试分离降维
reducer = umap.UMAP(random_state=42)
embedding_train = reducer.fit_transform(X_train)
embedding_test = reducer.transform(X_test)
```

### 3.3 kNN分类评估

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

def evaluate_with_knn(embedding_train, embedding_test, y_train, y_test, k=100):
    """使用kNN分类器评估降维质量"""
    knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    knn.fit(embedding_train, y_train)
    y_pred = knn.predict(embedding_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    return accuracy, f1
```

### 3.4 可视化

```python
import matplotlib.pyplot as plt

def plot_embedding(embedding, labels, title="UMAP Embedding"):
    """可视化UMAP嵌入"""
    plt.figure(figsize=(12, 10))
    plt.scatter(
        embedding[:, 0], 
        embedding[:, 1], 
        c=labels, 
        cmap="Spectral", 
        s=0.1
    )
    plt.colorbar()
    plt.title(title, fontsize=18)
    plt.show()

def plot_comparison(embeddings_dict, labels):
    """对比多个降维结果"""
    n = len(embeddings_dict)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 6))
    
    for ax, (name, embedding) in zip(axes, embeddings_dict.items()):
        ax.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="Spectral", s=1)
        ax.set_title(name)
    
    plt.tight_layout()
    plt.show()
```

---

## 4. 文件索引

| 文件路径 | 功能描述 |
|---------|---------|
| `examples/plot_mnist_example.py` | 官方基础MNIST降维示例 |
| `examples/mnist_transform_new_data.py` | 官方新数据转换示例 |
| `tests_our/test_mnist.py` | kNN分类准确性测试（论文方法） |
| `tests_our/test_semantic_umap_full.py` | SemanticUMAP对比测试 |
| `tests_our/test_dino_v2.py` | DINO-v2特征提取测试 |
| `tests_our/SemanticUMAP测试报告.md` | 测试报告 |
| `notebooks/MNIST_Landmarks.ipynb` | Landmarks示例notebook |
| `notebooks/Parametric_UMAP/*.ipynb` | 参数化UMAP示例 |

---

## 5. 运行命令汇总

```bash
# 运行kNN分类准确性测试
C:\Users\srz\miniconda3\envs\umap-py310\python.exe tests_our\test_mnist.py

# 运行SemanticUMAP测试
C:\Users\srz\miniconda3\envs\umap-py310\python.exe tests_our\test_semantic_umap_full.py

# 运行DINO-v2特征提取测试
C:\Users\srz\miniconda3\envs\umap-py310\python.exe tests_our\test_dino_v2.py

# 运行官方示例
python examples/plot_mnist_example.py
python examples/mnist_transform_new_data.py
```

---

**文档版本**: 1.0  
**最后更新**: 2026-04-11
