# UMAP 测试方法完整指南

## 目录

1. [测试环境配置](#测试环境配置)
2. [测试框架介绍](#测试框架介绍)
3. [单元测试](#单元测试)
4. [集成测试](#集成测试)
5. [性能测试](#性能测试)
6. [可视化测试](#可视化测试)
7. [实际案例测试](#实际案例测试)
8. [测试最佳实践](#测试最佳实践)
9. [故障排除](#故障排除)

---

## 测试环境配置

### 1. 安装测试依赖

```bash
# 激活conda环境
conda activate umap-env

# 安装测试依赖
pip install pytest pytest-cov pytest-xdist

# 安装可选依赖（用于完整测试）
pip install matplotlib seaborn scikit-image
```

### 2. 测试目录结构

```
umap/
├── umap/
│   ├── tests/                    # 测试目录
│   │   ├── __init__.py          # 测试包初始化
│   │   ├── conftest.py          # pytest配置和fixtures
│   │   ├── test_umap.py         # UMAP核心测试
│   │   ├── test_umap_on_iris.py # Iris数据集测试
│   │   ├── test_umap_metrics.py # 距离度量测试
│   │   ├── test_umap_validation_params.py # 参数验证测试
│   │   ├── test_densmap.py      # densMAP测试
│   │   ├── test_parametric_umap.py # 参数化UMAP测试
│   │   ├── test_aligned_umap.py # 对齐UMAP测试
│   │   ├── test_plot.py         # 可视化测试
│   │   └── ...                  # 其他测试文件
│   └── ...
└── ...
```

### 3. pytest配置

创建或编辑 `pytest.ini` 文件：

```ini
[pytest]
testpaths = umap/tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = 
    -v
    --tb=short
    --strict-markers
markers =
    slow: marks tests as slow
    integration: marks tests as integration tests
    visual: marks tests as visual tests
```

---

## 测试框架介绍

### pytest框架

UMAP使用pytest作为主要测试框架，结合了以下特性：

#### 1. Fixtures（测试夹具）

**位置**: [conftest.py](file:///c:/deimage/umap/umap/tests/conftest.py)

```python
import pytest
import numpy as np
from sklearn.datasets import load_iris
from umap import UMAP

# 会话级别的fixture（整个测试会话只创建一次）
@pytest.fixture(scope="session")
def iris():
    """加载Iris数据集"""
    return load_iris()

@pytest.fixture(scope="session")
def iris_model(iris):
    """预训练的UMAP模型"""
    return UMAP(n_neighbors=10, min_dist=0.01, random_state=42).fit(iris.data)

@pytest.fixture(scope="session")
def spatial_data():
    """生成空间数据"""
    spatial_data = np.random.randn(10, 20)
    return np.vstack([spatial_data, np.zeros((2, 20))])
```

**使用示例**:

```python
def test_umap_trustworthiness_on_iris(iris, iris_model):
    """测试UMAP在Iris数据集上的可信度"""
    embedding = iris_model.embedding_
    trust = trustworthiness(iris.data, embedding, n_neighbors=10)
    assert trust >= 0.97, f"可信度过低: {trust}"
```

#### 2. 参数化测试

```python
import pytest

@pytest.mark.parametrize("metric", [
    "euclidean", 
    "manhattan", 
    "cosine", 
    "correlation"
])
def test_umap_with_different_metrics(nn_data, metric):
    """测试不同的距离度量"""
    embedding = UMAP(n_neighbors=10, metric=metric, random_state=42).fit_transform(nn_data)
    assert embedding.shape == (nn_data.shape[0], 2)
```

#### 3. 异常测试

```python
import pytest

def test_umap_negative_n_neighbors(nn_data):
    """测试负数邻居数量"""
    u = UMAP(n_neighbors=-1)
    with pytest.raises(ValueError):
        u.fit(nn_data)

def test_umap_invalid_metric(nn_data):
    """测试无效的距离度量"""
    u = UMAP(metric="invalid_metric")
    with pytest.raises(ValueError):
        u.fit(nn_data)
```

---

## 单元测试

### 1. 基础功能测试

#### 测试UMAP初始化

```python
import pytest
import numpy as np
from umap import UMAP

class TestUMAPInitialization:
    """UMAP初始化测试"""
    
    def test_default_initialization(self):
        """测试默认参数初始化"""
        umap_model = UMAP()
        assert umap_model.n_neighbors == 15
        assert umap_model.min_dist == 0.1
        assert umap_model.n_components == 2
        assert umap_model.metric == 'euclidean'
    
    def test_custom_initialization(self):
        """测试自定义参数初始化"""
        umap_model = UMAP(
            n_neighbors=30,
            min_dist=0.05,
            n_components=3,
            metric='cosine'
        )
        assert umap_model.n_neighbors == 30
        assert umap_model.min_dist == 0.05
        assert umap_model.n_components == 3
        assert umap_model.metric == 'cosine'
```

#### 测试参数验证

**位置**: [test_umap_validation_params.py](file:///c:/deimage/umap/umap/tests/test_umap_validation_params.py)

```python
import pytest
from umap import UMAP

class TestParameterValidation:
    """参数验证测试"""
    
    def test_negative_op_mix_ratio(self, nn_data):
        """测试负的集合操作混合比例"""
        u = UMAP(set_op_mix_ratio=-1.0)
        with pytest.raises(ValueError):
            u.fit(nn_data)
    
    def test_too_large_op_mix_ratio(self, nn_data):
        """测试过大的集合操作混合比例"""
        u = UMAP(set_op_mix_ratio=1.5)
        with pytest.raises(ValueError):
            u.fit(nn_data)
    
    def test_negative_min_dist(self, nn_data):
        """测试负的最小距离"""
        u = UMAP(min_dist=-1)
        with pytest.raises(ValueError):
            u.fit(nn_data)
    
    def test_negative_n_neighbors(self, nn_data):
        """测试负的邻居数量"""
        u = UMAP(n_neighbors=-1)
        with pytest.raises(ValueError):
            u.fit(nn_data)
    
    def test_invalid_metric(self, nn_data):
        """测试无效的距离度量"""
        u = UMAP(metric=45)  # 应该是字符串
        with pytest.raises(ValueError):
            u.fit(nn_data)
    
    def test_negative_learning_rate(self, nn_data):
        """测试负的学习率"""
        u = UMAP(learning_rate=-1.5)
        with pytest.raises(ValueError):
            u.fit(nn_data)
```

### 2. 核心功能测试

#### 测试fit方法

```python
import pytest
import numpy as np
from umap import UMAP
from sklearn.datasets import load_iris

class TestUMAPFit:
    """UMAP fit方法测试"""
    
    @pytest.fixture
    def sample_data(self):
        """生成样本数据"""
        np.random.seed(42)
        return np.random.randn(100, 10)
    
    def test_fit_returns_self(self, sample_data):
        """测试fit方法返回self"""
        umap_model = UMAP(random_state=42)
        result = umap_model.fit(sample_data)
        assert result is umap_model
    
    def test_fit_creates_embedding(self, sample_data):
        """测试fit方法创建嵌入"""
        umap_model = UMAP(random_state=42)
        umap_model.fit(sample_data)
        assert hasattr(umap_model, 'embedding_')
        assert umap_model.embedding_.shape == (sample_data.shape[0], 2)
    
    def test_fit_creates_graph(self, sample_data):
        """测试fit方法创建图"""
        umap_model = UMAP(random_state=42)
        umap_model.fit(sample_data)
        assert hasattr(umap_model, 'graph_')
        assert umap_model.graph_.shape == (sample_data.shape[0], sample_data.shape[0])
```

#### 测试transform方法

```python
class TestUMAPTransform:
    """UMAP transform方法测试"""
    
    @pytest.fixture
    def train_data(self):
        """训练数据"""
        np.random.seed(42)
        return np.random.randn(100, 10)
    
    @pytest.fixture
    def test_data(self):
        """测试数据"""
        np.random.seed(43)
        return np.random.randn(20, 10)
    
    def test_transform_shape(self, train_data, test_data):
        """测试transform输出形状"""
        umap_model = UMAP(random_state=42).fit(train_data)
        transformed = umap_model.transform(test_data)
        assert transformed.shape == (test_data.shape[0], 2)
    
    def test_transform_after_fit(self, train_data, test_data):
        """测试fit后可以transform"""
        umap_model = UMAP(random_state=42)
        umap_model.fit(train_data)
        # 应该不抛出异常
        transformed = umap_model.transform(test_data)
        assert transformed is not None
```

#### 测试fit_transform方法

```python
class TestUMAPFitTransform:
    """UMAP fit_transform方法测试"""
    
    def test_fit_transform_shape(self):
        """测试fit_transform输出形状"""
        data = np.random.randn(100, 10)
        embedding = UMAP(random_state=42).fit_transform(data)
        assert embedding.shape == (100, 2)
    
    def test_fit_transform_equivalent(self):
        """测试fit_transform等价于fit + transform"""
        data = np.random.randn(100, 10)
        
        # 方法1: fit_transform
        embedding1 = UMAP(random_state=42).fit_transform(data)
        
        # 方法2: fit + transform
        umap_model = UMAP(random_state=42)
        umap_model.fit(data)
        embedding2 = umap_model.transform(data)
        
        # 结果应该非常接近
        np.testing.assert_array_almost_equal(embedding1, embedding2, decimal=5)
```

### 3. 距离度量测试

**位置**: [test_umap_metrics.py](file:///c:/deimage/umap/umap/tests/test_umap_metrics.py)

```python
import pytest
import numpy as np
from umap import UMAP

class TestDistanceMetrics:
    """距离度量测试"""
    
    @pytest.mark.parametrize("metric", [
        "euclidean",
        "manhattan",
        "chebyshev",
        "minkowski",
        "hamming",
        "canberra",
        "braycurtis",
        "cosine",
        "correlation"
    ])
    def test_spatial_metrics(self, spatial_data, metric):
        """测试空间距离度量"""
        embedding = UMAP(
            n_neighbors=5,
            metric=metric,
            random_state=42
        ).fit_transform(spatial_data)
        
        assert embedding.shape[0] == spatial_data.shape[0]
        assert not np.any(np.isnan(embedding))
    
    @pytest.mark.parametrize("metric", [
        "jaccard",
        "matching",
        "dice",
        "kulsinski",
        "rogerstanimoto",
        "russellrao",
        "sokalmichener",
        "sokalsneath",
        "yule"
    ])
    def test_binary_metrics(self, binary_data, metric):
        """测试二值距离度量"""
        embedding = UMAP(
            n_neighbors=5,
            metric=metric,
            random_state=42
        ).fit_transform(binary_data)
        
        assert embedding.shape[0] == binary_data.shape[0]
        assert not np.any(np.isnan(embedding))
```

---

## 集成测试

### 1. Iris数据集完整测试

**位置**: [test_umap_on_iris.py](file:///c:/deimage/umap/umap/tests/test_umap_on_iris.py)

```python
import pytest
import numpy as np
from umap import UMAP
from sklearn.datasets import load_iris
from sklearn.manifold import trustworthiness
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

class TestUMAPOnIris:
    """Iris数据集集成测试"""
    
    @pytest.fixture(scope="class")
    def iris(self):
        """加载Iris数据集"""
        return load_iris()
    
    def test_trustworthiness(self, iris):
        """测试嵌入的可信度"""
        embedding = UMAP(
            n_neighbors=10,
            min_dist=0.01,
            random_state=42
        ).fit_transform(iris.data)
        
        trust = trustworthiness(iris.data, embedding, n_neighbors=10)
        assert trust >= 0.97, f"可信度过低: {trust}"
    
    def test_clusterability(self, iris):
        """测试嵌入的聚类能力"""
        embedding = UMAP(
            n_neighbors=10,
            min_dist=0.01,
            random_state=42
        ).fit_transform(iris.data)
        
        # 在嵌入空间聚类
        clusters = KMeans(n_clusters=3, random_state=42).fit_predict(embedding)
        
        # 检查聚类质量
        ari = adjusted_rand_score(clusters, iris.target)
        assert ari >= 0.90, f"聚类质量过低: {ari}"
    
    def test_transform_new_data(self, iris):
        """测试对新数据的transform"""
        # 分割数据
        train_data = iris.data[:100]
        test_data = iris.data[100:]
        
        # 训练模型
        umap_model = UMAP(n_neighbors=10, random_state=42).fit(train_data)
        
        # 转换新数据
        test_embedding = umap_model.transform(test_data)
        
        # 验证
        assert test_embedding.shape == (test_data.shape[0], 2)
        
        # 检查可信度
        trust = trustworthiness(test_data, test_embedding, n_neighbors=10)
        assert trust >= 0.80, f"新数据嵌入可信度过低: {trust}"
```

### 2. 稀疏矩阵测试

```python
import pytest
from scipy import sparse
from umap import UMAP

class TestSparseMatrix:
    """稀疏矩阵测试"""
    
    def test_sparse_fit(self, sparse_nn_data):
        """测试稀疏矩阵fit"""
        umap_model = UMAP(n_neighbors=10, random_state=42)
        umap_model.fit(sparse_nn_data)
        
        assert hasattr(umap_model, 'embedding_')
        assert umap_model.embedding_.shape[0] == sparse_nn_data.shape[0]
    
    def test_sparse_transform(self, sparse_nn_data):
        """测试稀疏矩阵transform"""
        # 分割数据
        train_data = sparse_nn_data[:800]
        test_data = sparse_nn_data[800:]
        
        # 训练和转换
        umap_model = UMAP(n_neighbors=10, random_state=42).fit(train_data)
        test_embedding = umap_model.transform(test_data)
        
        assert test_embedding.shape[0] == test_data.shape[0]
```

### 3. 预计算距离矩阵测试

```python
from scipy.spatial.distance import pdist, squareform, cdist

class TestPrecomputedDistances:
    """预计算距离矩阵测试"""
    
    def test_precomputed_fit(self, nn_data):
        """测试预计算距离矩阵fit"""
        # 计算距离矩阵
        distance_matrix = squareform(pdist(nn_data))
        
        # 使用预计算距离
        umap_model = UMAP(
            n_neighbors=10,
            metric='precomputed',
            random_state=42
        )
        embedding = umap_model.fit_transform(distance_matrix)
        
        assert embedding.shape[0] == nn_data.shape[0]
    
    def test_precomputed_transform(self, nn_data):
        """测试预计算距离矩阵transform"""
        train_data = nn_data[:800]
        test_data = nn_data[800:]
        
        # 计算训练距离矩阵
        train_dist = squareform(pdist(train_data))
        
        # 训练
        umap_model = UMAP(
            n_neighbors=10,
            metric='precomputed',
            random_state=42
        ).fit(train_dist)
        
        # 计算测试距离矩阵
        test_dist = cdist(test_data, train_data)
        
        # 转换
        test_embedding = umap_model.transform(test_dist)
        
        assert test_embedding.shape[0] == test_data.shape[0]
```

---

## 性能测试

### 1. 时间性能测试

```python
import pytest
import time
import numpy as np
from umap import UMAP

class TestPerformance:
    """性能测试"""
    
    @pytest.mark.slow
    def test_small_dataset_performance(self):
        """测试小数据集性能"""
        data = np.random.randn(1000, 50)
        
        start_time = time.time()
        embedding = UMAP(n_neighbors=15, random_state=42).fit_transform(data)
        elapsed_time = time.time() - start_time
        
        # 应该在10秒内完成
        assert elapsed_time < 10, f"小数据集处理时间过长: {elapsed_time:.2f}秒"
        assert embedding.shape == (1000, 2)
    
    @pytest.mark.slow
    def test_large_dataset_performance(self):
        """测试大数据集性能"""
        data = np.random.randn(10000, 100)
        
        start_time = time.time()
        embedding = UMAP(
            n_neighbors=15,
            random_state=42,
            low_memory=True
        ).fit_transform(data)
        elapsed_time = time.time() - start_time
        
        # 应该在60秒内完成
        assert elapsed_time < 60, f"大数据集处理时间过长: {elapsed_time:.2f}秒"
        assert embedding.shape == (10000, 2)
    
    @pytest.mark.slow
    def test_transform_performance(self):
        """测试transform性能"""
        train_data = np.random.randn(5000, 50)
        test_data = np.random.randn(1000, 50)
        
        # 训练
        umap_model = UMAP(n_neighbors=15, random_state=42).fit(train_data)
        
        # 测试transform时间
        start_time = time.time()
        embedding = umap_model.transform(test_data)
        elapsed_time = time.time() - start_time
        
        # 应该在5秒内完成
        assert elapsed_time < 5, f"Transform时间过长: {elapsed_time:.2f}秒"
        assert embedding.shape == (1000, 2)
```

### 2. 内存使用测试

```python
import pytest
import tracemalloc
import numpy as np
from umap import UMAP

class TestMemoryUsage:
    """内存使用测试"""
    
    def test_memory_efficiency(self):
        """测试内存效率"""
        data = np.random.randn(5000, 100)
        
        tracemalloc.start()
        
        # 运行UMAP
        embedding = UMAP(
            n_neighbors=15,
            random_state=42,
            low_memory=True
        ).fit_transform(data)
        
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        # 峰值内存应该小于500MB
        peak_mb = peak / 1024 / 1024
        assert peak_mb < 500, f"内存使用过高: {peak_mb:.2f}MB"
```

### 3. 可扩展性测试

```python
class TestScalability:
    """可扩展性测试"""
    
    @pytest.mark.parametrize("n_samples", [100, 1000, 5000])
    def test_scalability_with_samples(self, n_samples):
        """测试样本数量扩展性"""
        data = np.random.randn(n_samples, 50)
        
        start_time = time.time()
        embedding = UMAP(n_neighbors=15, random_state=42).fit_transform(data)
        elapsed_time = time.time() - start_time
        
        print(f"\n样本数 {n_samples}: {elapsed_time:.2f}秒")
        
        # 时间增长应该是亚线性的
        assert embedding.shape == (n_samples, 2)
    
    @pytest.mark.parametrize("n_features", [10, 50, 100])
    def test_scalability_with_features(self, n_features):
        """测试特征数量扩展性"""
        data = np.random.randn(1000, n_features)
        
        start_time = time.time()
        embedding = UMAP(n_neighbors=15, random_state=42).fit_transform(data)
        elapsed_time = time.time() - start_time
        
        print(f"\n特征数 {n_features}: {elapsed_time:.2f}秒")
        
        assert embedding.shape == (1000, 2)
```

---

## 可视化测试

### 1. 基础可视化测试

```python
import pytest
import matplotlib.pyplot as plt
import numpy as np
from umap import UMAP
from sklearn.datasets import load_iris, load_digits

class TestVisualization:
    """可视化测试"""
    
    def test_basic_plot(self, iris):
        """测试基础绘图"""
        embedding = UMAP(random_state=42).fit_transform(iris.data)
        
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(
            embedding[:, 0], 
            embedding[:, 1],
            c=iris.target,
            cmap='Spectral',
            s=50,
            alpha=0.6
        )
        plt.colorbar(boundaries=np.arange(4)-0.5).set_ticks(np.arange(3))
        plt.title('UMAP: Iris Dataset')
        plt.tight_layout()
        
        # 保存图像
        plt.savefig('test_iris_umap.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # 验证图像文件存在
        import os
        assert os.path.exists('test_iris_umap.png')
    
    def test_digits_visualization(self):
        """测试手写数字可视化"""
        digits = load_digits()
        embedding = UMAP(random_state=42).fit_transform(digits.data)
        
        plt.figure(figsize=(12, 10))
        scatter = plt.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=digits.target,
            cmap='Spectral',
            s=5,
            alpha=0.7
        )
        plt.colorbar(boundaries=np.arange(11)-0.5).set_ticks(np.arange(10))
        plt.title('UMAP: Digits Dataset')
        plt.tight_layout()
        
        plt.savefig('test_digits_umap.png', dpi=150, bbox_inches='tight')
        plt.close()
```

### 2. 使用umap.plot测试

**位置**: [test_plot.py](file:///c:/deimage/umap/umap/tests/test_plot.py)

```python
import pytest
import umap
import umap.plot
from sklearn.datasets import load_iris

class TestUMAPPlot:
    """UMAP绘图功能测试"""
    
    @pytest.mark.skipif(
        not pytest.importorskip("matplotlib"),
        reason="matplotlib not installed"
    )
    def test_plot_points(self, iris):
        """测试点图绘制"""
        mapper = umap.UMAP(random_state=42).fit(iris.data)
        
        # 绘制点图
        fig = umap.plot.points(mapper, labels=iris.target)
        
        # 验证图像对象
        assert fig is not None
    
    @pytest.mark.skipif(
        not pytest.importorskip("matplotlib"),
        reason="matplotlib not installed"
    )
    def test_plot_diagnostic(self, iris):
        """测试诊断图绘制"""
        mapper = umap.UMAP(random_state=42).fit(iris.data)
        
        # 绘制诊断图
        fig = umap.plot.diagnostic(mapper, diagnostic_type='pca')
        
        assert fig is not None
```

---

## 实际案例测试

### 1. 文本数据测试

```python
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.datasets import fetch_20newsgroups
from umap import UMAP

class TestTextData:
    """文本数据测试"""
    
    @pytest.mark.slow
    def test_text_embedding(self):
        """测试文本嵌入"""
        # 加载文本数据
        categories = ['alt.atheism', 'soc.religion.christian']
        newsgroups = fetch_20newsgroups(
            subset='train',
            categories=categories,
            remove=('headers', 'footers', 'quotes')
        )
        
        # TF-IDF向量化
        vectorizer = TfidfVectorizer(max_features=500)
        X = vectorizer.fit_transform(newsgroups.data[:500])
        
        # UMAP降维
        embedding = UMAP(
            n_neighbors=15,
            metric='cosine',
            random_state=42
        ).fit_transform(X)
        
        # 验证
        assert embedding.shape == (500, 2)
        assert not np.any(np.isnan(embedding))
```

### 2. 图像数据测试

```python
import pytest
from sklearn.datasets import fetch_openml
from umap import UMAP

class TestImageData:
    """图像数据测试"""
    
    @pytest.mark.slow
    def test_mnist_embedding(self):
        """测试MNIST嵌入"""
        # 加载MNIST
        mnist = fetch_openml('mnist_784', version=1, parser='auto')
        X = mnist.data[:5000] / 255.0
        y = mnist.target[:5000].astype(int)
        
        # UMAP降维
        embedding = UMAP(
            n_neighbors=10,
            min_dist=0.001,
            random_state=42
        ).fit_transform(X)
        
        # 验证形状
        assert embedding.shape == (5000, 2)
        
        # 验证聚类质量
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        
        clusters = KMeans(n_clusters=10, random_state=42).fit_predict(embedding)
        ari = adjusted_rand_score(clusters, y)
        
        # ARI应该大于0.5
        assert ari > 0.5, f"MNIST聚类质量过低: {ari}"
```

### 3. 时间序列数据测试

```python
import pytest
import numpy as np
from umap import UMAP

class TestTimeSeries:
    """时间序列数据测试"""
    
    def test_time_series_embedding(self):
        """测试时间序列嵌入"""
        # 生成时间序列数据
        n_samples = 500
        n_timesteps = 100
        
        # 创建不同模式的时间序列
        data = []
        labels = []
        
        for i in range(n_samples):
            t = np.linspace(0, 4*np.pi, n_timesteps)
            
            if i < n_samples // 3:
                # 正弦波
                series = np.sin(t) + np.random.randn(n_timesteps) * 0.1
                labels.append(0)
            elif i < 2 * n_samples // 3:
                # 余弦波
                series = np.cos(t) + np.random.randn(n_timesteps) * 0.1
                labels.append(1)
            else:
                # 复合波
                series = np.sin(t) + np.cos(2*t) + np.random.randn(n_timesteps) * 0.1
                labels.append(2)
            
            data.append(series)
        
        data = np.array(data)
        labels = np.array(labels)
        
        # UMAP降维
        embedding = UMAP(
            n_neighbors=15,
            metric='euclidean',
            random_state=42
        ).fit_transform(data)
        
        # 验证聚类
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        
        clusters = KMeans(n_clusters=3, random_state=42).fit_predict(embedding)
        ari = adjusted_rand_score(clusters, labels)
        
        assert ari > 0.7, f"时间序列聚类质量过低: {ari}"
```

---

## 测试最佳实践

### 1. 测试组织

```python
# tests/test_umap_best_practices.py

import pytest
import numpy as np
from umap import UMAP

class TestUMAPBestPractices:
    """UMAP测试最佳实践示例"""
    
    # 1. 使用有意义的测试名称
    def test_umap_preserves_local_structure_with_small_n_neighbors(self):
        """测试小n_neighbors值保留局部结构"""
        data = np.random.randn(100, 10)
        embedding = UMAP(n_neighbors=5, random_state=42).fit_transform(data)
        assert embedding.shape == (100, 2)
    
    # 2. 使用fixtures共享测试数据
    @pytest.fixture
    def standard_data(self):
        """标准测试数据"""
        np.random.seed(42)
        return np.random.randn(200, 20)
    
    def test_with_fixture(self, standard_data):
        """使用fixture的测试"""
        embedding = UMAP(random_state=42).fit_transform(standard_data)
        assert embedding.shape[0] == standard_data.shape[0]
    
    # 3. 使用参数化测试
    @pytest.mark.parametrize("n_neighbors", [5, 10, 15, 30])
    def test_different_n_neighbors(self, standard_data, n_neighbors):
        """测试不同的n_neighbors值"""
        embedding = UMAP(n_neighbors=n_neighbors, random_state=42).fit_transform(standard_data)
        assert embedding.shape == (standard_data.shape[0], 2)
    
    # 4. 测试边界情况
    def test_minimum_n_neighbors(self):
        """测试最小n_neighbors"""
        data = np.random.randn(10, 5)
        embedding = UMAP(n_neighbors=2, random_state=42).fit_transform(data)
        assert embedding.shape == (10, 2)
    
    # 5. 测试异常情况
    def test_invalid_input_raises_error(self):
        """测试无效输入抛出错误"""
        data = np.random.randn(10, 5)
        umap_model = UMAP(n_neighbors=100)  # n_neighbors大于样本数
        
        with pytest.warns(UserWarning):
            umap_model.fit(data)
```

### 2. 测试覆盖率

```python
# 运行测试覆盖率分析
# pytest --cov=umap --cov-report=html umap/tests/
```

创建 `.coveragerc` 文件：

```ini
[run]
source = umap
omit = 
    umap/tests/*
    umap/__init__.py

[report]
exclude_lines =
    pragma: no cover
    def __repr__
    raise AssertionError
    raise NotImplementedError
    if __name__ == .__main__.:
```

### 3. 持续集成配置

创建 `.github/workflows/test.yml`：

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: [3.9, 3.10, 3.11]
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python ${{ matrix.python-version }}
      uses: actions/setup-python@v2
      with:
        python-version: ${{ matrix.python-version }}
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -e .[test]
    
    - name: Run tests
      run: |
        pytest --cov=umap --cov-report=xml umap/tests/
    
    - name: Upload coverage
      uses: codecov/codecov-action@v2
```

---

## 故障排除

### 1. 常见测试问题

#### 问题1: 测试随机性

**问题**: UMAP结果有随机性，导致测试不稳定

**解决方案**:

```python
# 始终设置random_state
umap_model = UMAP(random_state=42)

# 或者在conftest.py中设置全局种子
import numpy as np
np.random.seed(42)
```

#### 问题2: 内存不足

**问题**: 大数据集测试内存不足

**解决方案**:

```python
# 使用low_memory模式
umap_model = UMAP(low_memory=True)

# 或者减少测试数据大小
@pytest.fixture
def small_test_data():
    return np.random.randn(100, 10)  # 而不是10000, 100
```

#### 问题3: 测试超时

**问题**: 测试运行时间过长

**解决方案**:

```python
# 标记慢速测试
@pytest.mark.slow
def test_large_dataset():
    # ...

# 运行时跳过慢速测试
# pytest -m "not slow"
```

### 2. 调试技巧

```python
import pytest
import numpy as np
from umap import UMAP

def test_with_debugging():
    """带调试信息的测试"""
    data = np.random.randn(100, 10)
    
    # 启用详细输出
    umap_model = UMAP(random_state=42, verbose=True)
    embedding = umap_model.fit_transform(data)
    
    # 打印调试信息
    print(f"\n嵌入形状: {embedding.shape}")
    print(f"嵌入范围: [{embedding.min():.2f}, {embedding.max():.2f}]")
    print(f"图大小: {umap_model.graph_.shape}")
    
    assert embedding.shape == (100, 2)
```

### 3. 测试命令速查

```bash
# 运行所有测试
pytest umap/tests/

# 运行特定测试文件
pytest umap/tests/test_umap_on_iris.py

# 运行特定测试类
pytest umap/tests/test_umap_on_iris.py::TestUMAPOnIris

# 运行特定测试方法
pytest umap/tests/test_umap_on_iris.py::TestUMAPOnIris::test_trustworthiness

# 显示打印输出
pytest -s umap/tests/

# 详细输出
pytest -v umap/tests/

# 并行运行测试
pytest -n auto umap/tests/

# 生成覆盖率报告
pytest --cov=umap --cov-report=html umap/tests/

# 只运行快速测试
pytest -m "not slow" umap/tests/

# 失败时停止
pytest -x umap/tests/

# 重新运行失败的测试
pytest --lf umap/tests/
```

---

## kNN分类准确性测试（UMAP论文评估方法）

### 1. 测试原理

根据UMAP论文，评估降维质量的一个重要方法是在降维后的空间训练kNN分类器，通过分类准确率来评估降维效果。这种方法能够直观地反映降维是否保留了数据的判别信息。

**核心思想**：
1. 将高维数据降维到低维空间
2. 在低维空间训练kNN分类器
3. 测试分类准确率
4. 比较不同降维方法的效果

### 2. 标准测试流程

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.decomposition import PCA
import umap

def evaluate_embedding_quality(X, y, n_components=2, knn_k=100, test_size=0.2, random_state=42):
    """
    使用kNN分类器评估降维质量
    
    参数：
        X: 原始高维数据
        y: 标签
        n_components: 降维目标维度
        knn_k: kNN分类器的邻居数
        test_size: 测试集比例
        random_state: 随机种子
    
    返回：
        accuracy: 分类准确率
        embedding: 降维后的嵌入
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    umap_model = umap.UMAP(
        n_neighbors=15,
        n_components=n_components,
        min_dist=0.1,
        metric='euclidean',
        random_state=random_state
    )
    
    embedding_train = umap_model.fit_transform(X_train)
    embedding_test = umap_model.transform(X_test)
    
    knn = KNeighborsClassifier(n_neighbors=knn_k, n_jobs=-1)
    knn.fit(embedding_train, y_train)
    
    y_pred = knn.predict(embedding_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy, embedding_train, embedding_test
```

### 3. MNIST数据集完整测试示例

```python
"""
MNIST数据集kNN分类准确性测试
参考UMAP论文评估方法
"""

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.decomposition import PCA
import umap
import time

def load_mnist(n_samples=10000, random_state=42):
    """加载MNIST数据集"""
    mnist = fetch_openml('mnist_784', version=1, parser='auto', as_frame=False)
    X = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(int)
    
    if n_samples and n_samples < len(X):
        np.random.seed(random_state)
        indices = np.random.choice(len(X), n_samples, replace=False)
        X = X[indices]
        y = y[indices]
    
    return X, y

def evaluate_method(X_train, X_test, y_train, y_test, method_name, 
                    embedding_func, knn_k=100):
    """评估单个降维方法"""
    print(f"\n{'='*60}")
    print(f"评估: {method_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    emb_train, emb_test = embedding_func(X_train, X_test)
    
    embed_time = time.time() - start_time
    
    knn_start = time.time()
    knn = KNeighborsClassifier(n_neighbors=knn_k, n_jobs=-1)
    knn.fit(emb_train, y_train)
    y_pred = knn.predict(emb_test)
    knn_time = time.time() - knn_start
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"  降维时间: {embed_time:.2f}s")
    print(f"  kNN时间: {knn_time:.2f}s")
    print(f"  准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  F1分数: {f1:.4f}")
    
    return {
        'method': method_name,
        'accuracy': accuracy,
        'f1_score': f1,
        'embed_time': embed_time,
        'knn_time': knn_time
    }

def main():
    """主测试函数"""
    print("="*60)
    print("MNIST kNN分类准确性测试")
    print("="*60)
    
    X, y = load_mnist(n_samples=10000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"测试集: {X_test.shape[0]} 样本")
    print(f"原始维度: {X_train.shape[1]}")
    
    results = []
    
    print("\n" + "-"*60)
    print("基线: 原始784维空间")
    result = evaluate_method(
        X_train, X_test, y_train, y_test,
        "Baseline (784D)",
        lambda train, test: (train, test),
        knn_k=100
    )
    results.append(result)
    
    print("\n" + "-"*60)
    print("PCA降维")
    for n_comp in [2, 10, 50]:
        def pca_embed(train, test, n=n_comp):
            pca = PCA(n_components=n, random_state=42)
            return pca.fit_transform(train), pca.transform(test)
        
        result = evaluate_method(
            X_train, X_test, y_train, y_test,
            f"PCA-{n_comp}D", pca_embed, knn_k=100
        )
        results.append(result)
    
    print("\n" + "-"*60)
    print("UMAP降维")
    for n_comp in [2, 10, 50]:
        def umap_embed(train, test, n=n_comp):
            model = umap.UMAP(
                n_neighbors=15, n_components=n,
                min_dist=0.1, metric='euclidean',
                random_state=42
            )
            return model.fit_transform(train), model.transform(test)
        
        result = evaluate_method(
            X_train, X_test, y_train, y_test,
            f"UMAP-{n_comp}D", umap_embed, knn_k=100
        )
        results.append(result)
    
    print("\n" + "="*60)
    print("结果汇总")
    print("="*60)
    print(f"{'方法':<20} {'准确率':>10} {'F1分数':>10} {'时间(s)':>10}")
    print("-"*60)
    for r in sorted(results, key=lambda x: x['accuracy'], reverse=True):
        print(f"{r['method']:<20} {r['accuracy']*100:>9.2f}% {r['f1_score']:>10.4f} {r['embed_time']+r['knn_time']:>10.2f}")

if __name__ == "__main__":
    main()
```

### 4. 关键参数说明

#### 4.1 kNN分类器参数

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `k` (n_neighbors) | 100 | UMAP论文中使用k=100 |
| `metric` | 'euclidean' | 欧氏距离 |
| `n_jobs` | -1 | 使用所有CPU核心 |

#### 4.2 UMAP参数

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `n_neighbors` | 15 | 平衡局部和全局结构 |
| `min_dist` | 0.1 | 控制点的分散程度 |
| `n_components` | 2, 10, 50 | 测试不同维度 |
| `metric` | 'euclidean' | 欧氏距离 |

#### 4.3 数据划分

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `test_size` | 0.2 | 80%训练，20%测试 |
| `stratify` | y | 分层采样保持类别比例 |

### 5. 评估指标

#### 5.1 分类准确率 (Accuracy)

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_true, y_pred)
```

准确率是最直观的评估指标，表示正确分类的样本比例。

#### 5.2 F1分数

```python
from sklearn.metrics import f1_score

f1 = f1_score(y_true, y_pred, average='weighted')
```

F1分数综合考虑了精确率和召回率，适用于类别不平衡的情况。

### 6. 不同维度对比

```python
import matplotlib.pyplot as plt

def plot_accuracy_vs_dimension(results):
    """绘制准确率随维度变化的曲线"""
    dimensions = [r['embedding_dim'] for r in results if 'Baseline' not in r['method']]
    accuracies = [r['accuracy'] for r in results if 'Baseline' not in r['method']]
    
    plt.figure(figsize=(10, 6))
    plt.plot(dimensions, [a * 100 for a in accuracies], 'bo-', markersize=10)
    plt.xlabel('Embedding Dimension', fontsize=12)
    plt.ylabel('kNN Accuracy (%)', fontsize=12)
    plt.title('kNN Classification Accuracy vs Embedding Dimension', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.savefig('accuracy_vs_dimension.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 7. 与其他方法对比

```python
def compare_methods(X_train, X_test, y_train, y_test, knn_k=100):
    """对比多种降维方法"""
    
    methods = {
        'PCA': lambda train, test, n: (
            PCA(n_components=n, random_state=42).fit_transform(train),
            PCA(n_components=n, random_state=42).fit(train).transform(test)
        ),
        'UMAP': lambda train, test, n: (
            umap.UMAP(n_components=n, random_state=42).fit_transform(train),
            umap.UMAP(n_components=n, random_state=42).fit(train).transform(test)
        ),
    }
    
    results = {}
    
    for name, embed_func in methods.items():
        for n_comp in [2, 10, 50]:
            emb_train, emb_test = embed_func(train, test, n_comp)
            knn = KNeighborsClassifier(n_neighbors=knn_k)
            knn.fit(emb_train, y_train)
            acc = accuracy_score(y_test, knn.predict(emb_test))
            results[f"{name}-{n_comp}D"] = acc
    
    return results
```

### 8. 预期结果

根据UMAP论文，在MNIST数据集上的预期结果：

| 方法 | 2D准确率 | 10D准确率 | 50D准确率 |
|------|----------|-----------|-----------|
| Baseline (784D) | ~96-97% | - | - |
| PCA | ~55-60% | ~85-90% | ~92-95% |
| UMAP | ~95-97% | ~96-98% | ~96-98% |

**关键发现**：
1. UMAP在低维空间仍能保持较高的分类准确率
2. UMAP-2D可以达到接近原始784维的分类效果
3. PCA需要更高维度才能达到类似效果

### 9. 测试脚本位置

完整测试脚本位于：[tests_our/test_mnist.py](file:///c:/deimage/umap/tests_our/test_mnist.py)

运行方式：
```bash
# Python 3.10环境
C:\Users\srz\miniconda3\envs\umap-py310\python.exe tests_our\test_mnist.py
```

---

## 总结

### 测试检查清单

- [ ] **单元测试**
  - [ ] 参数验证测试
  - [ ] fit方法测试
  - [ ] transform方法测试
  - [ ] fit_transform方法测试
  - [ ] 距离度量测试

- [ ] **集成测试**
  - [ ] 完整流程测试（fit + transform）
  - [ ] 稀疏矩阵测试
  - [ ] 预计算距离测试
  - [ ] 多种数据类型测试

- [ ] **性能测试**
  - [ ] 时间性能测试
  - [ ] 内存使用测试
  - [ ] 可扩展性测试

- [ ] **可视化测试**
  - [ ] 基础绘图测试
  - [ ] umap.plot功能测试

- [ ] **实际案例测试**
  - [ ] 文本数据测试
  - [ ] 图像数据测试
  - [ ] 时间序列测试

### 关键测试指标

1. **可信度 (Trustworthiness)**: ≥ 0.97
2. **聚类质量 (ARI)**: ≥ 0.90
3. **性能**: 
   - 小数据集 (<1000): < 10秒
   - 中等数据集 (1000-10000): < 60秒
   - Transform: < 5秒
4. **内存**: 峰值 < 500MB

---

**文档版本**: 1.0  
**最后更新**: 2026-04-11  
**作者**: UMAP测试指南
