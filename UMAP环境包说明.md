# UMAP Conda环境包说明文档

## 环境基本信息

| 项目 | 详情 |
|------|------|
| **环境名称** | `umap` |
| **Python版本** | 3.10 |
| **环境路径** | `C:\Users\srz\miniconda3\envs\umap` |
| **创建时间** | 2026-04-15 |
| **UMAP版本** | 0.5.12 |

---

## 环境激活方法

### 方法一：使用conda activate

```powershell
conda activate umap
```

### 方法二：直接使用Python解释器

```powershell
C:\Users\srz\miniconda3\envs\umap\python.exe your_script.py
```

---

## 核心包列表

### 1. UMAP核心依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **umap-learn** | 0.5.12 | UMAP降维算法核心库 |
| **numpy** | 2.2.5 | 数值计算基础库 |
| **scipy** | 1.15.3 | 科学计算库 |
| **scikit-learn** | 1.7.1 | 机器学习工具库 |
| **numba** | 0.65.0 | JIT编译加速库 |
| **llvmlite** | 0.47.0 | LLVM编译器绑定 |
| **tqdm** | 4.67.3 | 进度条库 |
| **pynndescent** | 0.6.0 | 近似最近邻搜索库 |
| **joblib** | 1.5.3 | 序列化和并行计算 |
| **threadpoolctl** | 3.5.0 | 线程池控制 |

### 2. 绘图与可视化依赖（umap.plot所需）

| 包名 | 版本 | 说明 |
|------|------|------|
| **matplotlib** | 3.10.8 | 基础绘图库 |
| **bokeh** | 3.8.2 | 交互式可视化库 |
| **holoviews** | 1.22.1 | 高级可视化库 |
| **datashader** | 0.18.2 | 大数据渲染库 |
| **scikit-image** | 0.25.2 | 图像处理库 |
| **colorcet** | 3.1.0 | 色彩映射库 |
| **pandas** | 2.3.3 | 数据处理与分析 |
| **seaborn** | 1.22.1 | 统计可视化 |
| **panel** | 1.8.9 | 交互式面板 |
| **param** | 2.3.2 | 参数化库 |
| **pyviz_comms** | 3.0.6 | PyViz通信库 |
| **networkx** | 3.4.2 | 图网络库 |
| **xarray** | 2025.4.0 | 多维数组处理 |

### 3. 图像处理依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **pillow** | 11.1.0 | Python图像处理库 |
| **imageio** | 2.37.3 | 图像读写库 |
| **tifffile** | 2025.2.18 | TIFF文件处理 |
| **lazy-loader** | 0.5 | 延迟加载 |

### 4. 数据处理依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **pandas** | 2.3.3 | 数据框处理 |
| **numpy** | 2.2.5 | 数值数组 |
| **numexpr** | 2.14.1 | 数值表达式计算 |
| **bottleneck** | 1.4.2 | 快速数值函数 |
| **pytz** | 2026.1.post1 | 时区处理 |
| **python-dateutil** | 2.9.0.post0 | 日期处理 |
| **tzdata** | 2025.3 | 时区数据 |

### 5. 网络与IO依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **requests** | 2.33.1 | HTTP请求库 |
| **urllib3** | 2.6.3 | URL处理库 |
| **charset-normalizer** | 3.4.4 | 字符编码检测 |
| **idna** | 3.11 | 国际化域名 |
| **certifi** | 2026.1.4 | SSL证书 |
| **PySocks** | 1.7.1 | SOCKS代理支持 |
| **win_inet_pton** | 1.1.0 | Windows网络支持 |

### 6. 模板与渲染依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **Jinja2** | 3.1.6 | 模板引擎 |
| **MarkupSafe** | 3.0.2 | 安全字符串 |
| **tornado** | 6.5.5 | Web框架（Bokeh依赖） |

### 7. 颜色与样式依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **colorcet** | 3.1.0 | 色彩映射 |
| **matplotlib** | 3.10.8 | 绘图样式 |
| **cycler** | 0.12.1 | 循环样式 |
| **kiwisolver** | 1.4.9 | 布局求解器 |
| **fonttools** | 4.62.1 | 字体工具 |
| **contourpy** | 1.3.1 | 等高线计算 |
| **xyzservices** | 2025.4.0 | 瓦片地图服务 |

### 8. Markdown与文档依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **Markdown** | 3.10 | Markdown解析 |
| **markdown-it-py** | 2.2.0 | Markdown解析器 |
| **mdit-py-plugins** | 0.5.0 | Markdown插件 |
| **mdurl** | 0.1.2 | Markdown URL处理 |
| **linkify-it-py** | 2.0.3 | 链接识别 |
| **uc-micro-py** | 1.0.3 | 微模式匹配 |
| **bleach** | 6.3.0 | HTML清理 |
| **html5lib** | 1.1 | HTML5解析 |
| **webencodings** | 0.5.1 | 网页编码 |

### 9. 数学与优化依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **scipy** | 1.15.3 | 科学计算 |
| **numpy** | 2.2.5 | 数值计算 |
| **toolz** | 1.1.0 | 函数式编程工具 |
| **multipledispatch** | 1.0.0 | 多重分派 |
| **pyct** | 0.6.0 | 编译工具 |

### 10. YAML与配置依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **PyYAML** | 6.0.3 | YAML解析 |
| **packaging** | 26.0 | 包版本管理 |

### 11. 系统与工具依赖

| 包名 | 版本 | 说明 |
|------|------|------|
| **setuptools** | 82.0.1 | 包管理工具 |
| **pip** | 26.0.1 | Python包安装器 |
| **wheel** | 0.46.3 | Wheel包格式 |
| **colorama** | 0.4.6 | 终端颜色 |
| **six** | 1.17.0 | Python 2/3兼容 |
| **typing_extensions** | 4.15.0 | 类型提示扩展 |
| **tomli** | 2.4.0 | TOML解析 |
| **cffi** | 2.0.0 | C FFI接口 |
| **pycparser** | 3.0 | C解析器 |
| **brotlicffi** | 1.2.0.0 | Brotli压缩 |
| **sip** | 6.15.1 | SIP绑定工具 |
| **PyQt6** | 6.11.0 | Qt6 GUI绑定 |
| **PyQt6_sip** | 13.11.1 | PyQt6 SIP |
| **narwhals** | 2.7.0 | DataFrame抽象层 |

---

## 包分类索引

### 按功能分类

#### 核心降维
- umap-learn, numpy, scipy, scikit-learn, numba, pynndescent

#### 数据处理
- pandas, numpy, xarray, numexpr, bottleneck, pytz, python-dateutil

#### 可视化与绘图
- matplotlib, bokeh, holoviews, datashader, panel, seaborn

#### 图像处理
- pillow, scikit-image, imageio, tifffile

#### 颜色与样式
- colorcet, matplotlib, cycler, kiwisolver, fonttools

#### 网络与IO
- requests, urllib3, Jinja2, tornado, PyYAML

#### 工具与辅助
- tqdm, joblib, threadpoolctl, toolz, six, packaging

---

## UMAP使用示例

### 基本降维

```python
import umap
import numpy as np

# 创建示例数据
X = np.random.rand(1000, 50)
y = np.random.randint(0, 10, 1000)

# 创建UMAP实例
reducer = umap.UMAP(
    n_neighbors=15,
    n_components=2,
    min_dist=0.1,
    metric='euclidean',
    random_state=42
)

# 拟合并变换
embedding = reducer.fit_transform(X)

print(f"输入形状: {X.shape}")
print(f"嵌入形状: {embedding.shape}")
```

### 使用umap.plot绘图

```python
import umap
import umap.plot
import pandas as pd
import numpy as np

# 创建示例数据
X = np.random.rand(1000, 50)
y = np.random.randint(0, 10, 1000)

# 降维
mapper = umap.UMAP(random_state=42).fit(X)

# 基础散点图
umap.plot.points(mapper, labels=y)

# 连接图
umap.plot.connectivity(mapper)

# 交互式图
umap.plot.interactive(mapper, labels=y)

# 诊断图
umap.plot.diagnostic(mapper, diagnostic_type='local_dim')
```

### 带标签的监督降维

```python
import umap
import numpy as np

# 创建示例数据
X = np.random.rand(1000, 50)
y = np.random.randint(0, 10, 1000)

# 监督UMAP
reducer = umap.UMAP(
    n_neighbors=15,
    n_components=2,
    target_metric='categorical',
    target_weight=0.5,
    random_state=42
)

# 使用标签信息
embedding = reducer.fit_transform(X, y=y)
```

---

## 环境配置历史

### 2026-04-15 初始创建
- 创建conda环境 `umap` (Python 3.10)
- 安装核心依赖：numpy, scipy, scikit-learn, numba, tqdm
- 通过pip安装：pynndescent, umap-learn

### 2026-04-15 添加绘图依赖
- 安装umap.plot所需依赖：
  - pandas, matplotlib, bokeh, holoviews
  - datashader, scikit-image, colorcet

---

## 注意事项

1. **umap.plot依赖**：使用`umap.plot`模块必须安装以下包：
   - pandas, matplotlib, datashader, bokeh, holoviews, scikit-image, colorcet

2. **性能优化**：
   - numba会自动JIT编译核心函数，首次运行可能较慢
   - 大数据集建议使用`low_memory=True`参数

3. **随机种子**：
   - 设置`random_state`参数可获得可复现的结果
   - 设置随机种子会禁用并行计算（`n_jobs=1`）

4. **内存使用**：
   - 大规模数据可考虑使用`metric='precomputed'`预计算距离矩阵
   - 使用`transform()`方法处理新数据时需要足够内存

---

## 相关文档

- UMAP官方文档：https://umap-learn.readthedocs.io/
- UMAP GitHub：https://github.com/lmcinnes/umap
- Matplotlib文档：https://matplotlib.org/
- Bokeh文档：https://docs.bokeh.org/
- HoloViews文档：https://holoviews.org/

---

## 包版本速查表

| 类别 | 包名 | 版本 |
|------|------|------|
| **核心** | Python | 3.10 |
| **核心** | umap-learn | 0.5.12 |
| **核心** | numpy | 2.2.5 |
| **核心** | scipy | 1.15.3 |
| **核心** | scikit-learn | 1.7.1 |
| **核心** | numba | 0.65.0 |
| **核心** | pynndescent | 0.6.0 |
| **绘图** | matplotlib | 3.10.8 |
| **绘图** | bokeh | 3.8.2 |
| **绘图** | holoviews | 1.22.1 |
| **绘图** | datashader | 0.18.2 |
| **绘图** | pandas | 2.3.3 |
| **图像处理** | scikit-image | 0.25.2 |
| **图像处理** | pillow | 11.1.0 |
| **颜色** | colorcet | 3.1.0 |
