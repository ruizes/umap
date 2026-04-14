"""
Semantic UMAP: 基于自监督语义特征的改进UMAP

核心创新：使用DINO-v2自监督预训练模型提取图像语义特征，
替换原始像素输入，构建更准确的多尺度k-NN图。
"""

import numpy as np
from typing import Optional, Union, List, Dict, Tuple
import warnings
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state

# 导入原始UMAP
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from umap import UMAP

# 导入改进模块
from .feature_extractor import FeatureExtractor, check_torch_availability
from .feature_preprocessor import FeaturePreprocessor
from .multiscale_knn import MultiScaleKNNBuilder


class SemanticUMAP(BaseEstimator):
    """
    Semantic UMAP: 基于自监督语义特征的改进UMAP
    
    核心创新：
    1. 使用DINO-v2提取图像语义特征
    2. 对语义特征进行预处理（归一化、去噪）
    3. 构建多尺度k-NN图（局部、平衡、全局）
    4. 融合多尺度拓扑信息进行降维
    
    参数：
        # 自监督模型参数
        model_name: str, 预训练模型名称 ('dino-v2-base')
        device: str, 计算设备 ('cuda', 'cpu' 或 'auto')
        freeze_model: bool, 是否冻结模型参数
        
        # 特征预处理参数
        normalize_features: bool, 是否L2归一化
        denoise_features: bool, 是否特征去噪
        gaussian_sigma: float, 高斯模糊标准差
        l1_lambda: float, L1正则化系数
        
        # 多尺度k-NN参数
        k_local: int, 局部尺度邻居数
        k_balance: int, 平衡尺度邻居数
        k_global: int, 全局尺度邻居数
        similarity_threshold: float, 相似度阈值
        
        # UMAP参数
        n_components: int, 输出维度
        n_neighbors: int, UMAP邻居数（用于融合后的图）
        min_dist: float, 最小距离
        metric: str, 距离度量
        random_state: int, 随机种子
        
        # 其他参数
        n_jobs: int, 并行任务数
        verbose: bool, 是否打印详细信息
    """
    
    def __init__(
        self,
        # 自监督模型参数
        model_name: str = 'dino-v2-base',
        device: str = 'auto',
        freeze_model: bool = True,
        
        # 特征预处理参数
        normalize_features: bool = True,
        denoise_features: bool = True,
        gaussian_sigma: float = 0.1,
        l1_lambda: float = 1e-5,
        
        # 多尺度k-NN参数
        k_local: int = 5,
        k_balance: int = 15,
        k_global: int = 50,
        similarity_threshold: float = 0.5,
        
        # UMAP参数
        n_components: int = 2,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = 'euclidean',
        random_state: Optional[int] = None,
        
        # 其他参数
        n_jobs: int = -1,
        verbose: bool = True
    ):
        # 自监督模型参数
        self.model_name = model_name
        self.device = device
        self.freeze_model = freeze_model
        
        # 特征预处理参数
        self.normalize_features = normalize_features
        self.denoise_features = denoise_features
        self.gaussian_sigma = gaussian_sigma
        self.l1_lambda = l1_lambda
        
        # 多尺度k-NN参数
        self.k_local = k_local
        self.k_balance = k_balance
        self.k_global = k_global
        self.similarity_threshold = similarity_threshold
        
        # UMAP参数
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        
        # 其他参数
        self.n_jobs = n_jobs
        self.verbose = verbose
        
        # 初始化组件
        self.feature_extractor = None
        self.feature_preprocessor = None
        self.multiscale_knn_builder = None
        self.umap_model = None
        
        # 存储中间结果
        self.semantic_features_ = None
        self.processed_features_ = None
        self.multiscale_graphs_ = None
        self.embedding_ = None
        
    def _initialize_components(self):
        """初始化各个组件"""
        if self.verbose:
            print("\n" + "="*60)
            print("初始化Semantic UMAP组件")
            print("="*60)
        
        # 1. 初始化特征提取器
        if self.verbose:
            print("\n[1/3] 初始化特征提取器...")
        check_torch_availability()
        self.feature_extractor = FeatureExtractor(
            model_name=self.model_name,
            device=self.device,
            freeze=self.freeze_model
        )
        
        # 2. 初始化特征预处理器
        if self.verbose:
            print("\n[2/3] 初始化特征预处理器...")
        self.feature_preprocessor = FeaturePreprocessor(
            normalize=self.normalize_features,
            denoise=self.denoise_features,
            gaussian_sigma=self.gaussian_sigma,
            l1_lambda=self.l1_lambda
        )
        
        # 3. 初始化多尺度k-NN构建器
        if self.verbose:
            print("\n[3/3] 初始化多尺度k-NN构建器...")
        self.multiscale_knn_builder = MultiScaleKNNBuilder(
            k_local=self.k_local,
            k_balance=self.k_balance,
            k_global=self.k_global,
            metric='cosine',  # 使用余弦距离
            similarity_threshold=self.similarity_threshold,
            n_jobs=self.n_jobs,
            verbose=self.verbose
        )
        
        if self.verbose:
            print("\n[OK] 所有组件初始化完成")
    
    def fit(
        self,
        X: Union[np.ndarray, List],
        y: Optional[np.ndarray] = None
    ):
        """
        训练Semantic UMAP模型
        
        参数：
            X: 输入数据
                - np.ndarray: 图像数组 (N, H, W, C) 或已提取的特征 (N, D)
                - List: 图像路径列表或PIL Image列表
            y: 标签（可选，用于监督学习）
            
        返回：
            self
        """
        if self.verbose:
            print("\n" + "="*60)
            print("开始训练Semantic UMAP")
            print("="*60)
        
        # 初始化组件
        if self.feature_extractor is None:
            self._initialize_components()
        
        # 步骤1: 提取语义特征
        if self.verbose:
            print("\n" + "="*60)
            print("步骤1: 提取语义特征")
            print("="*60)
        
        if isinstance(X, np.ndarray) and X.ndim == 2:
            # 如果输入已经是特征，跳过提取
            if self.verbose:
                print("  输入已是特征矩阵，跳过特征提取")
            self.semantic_features_ = X
        else:
            # 提取图像特征
            self.semantic_features_ = self.feature_extractor.extract_features(
                X, 
                batch_size=32,
                show_progress=self.verbose
            )
        
        # 步骤2: 预处理特征
        if self.verbose:
            print("\n" + "="*60)
            print("步骤2: 预处理语义特征")
            print("="*60)
        
        self.processed_features_ = self.feature_preprocessor.fit_transform(
            self.semantic_features_,
            verbose=self.verbose
        )
        
        # 步骤3: 构建多尺度k-NN图
        if self.verbose:
            print("\n" + "="*60)
            print("步骤3: 构建多尺度k-NN图")
            print("="*60)
        
        multiscale_knn = self.multiscale_knn_builder.build_multiscale_knn(
            self.processed_features_
        )
        
        if self.verbose:
            print("\n" + "="*60)
            print("步骤4: 融合多尺度k-NN图")
            print("="*60)
        
        fused_indices, fused_distances = self.multiscale_knn_builder.fuse_multiscale_graphs(
            n_samples=self.processed_features_.shape[0],
            target_k=self.n_neighbors,
            weights={'local': 0.3, 'balance': 0.4, 'global': 0.3}
        )
        
        if self.verbose:
            print("\n" + "="*60)
            print("步骤5: 使用融合图进行UMAP降维")
            print("="*60)
            print(f"  使用预计算的融合k-NN图")
            print(f"  邻居数: {self.n_neighbors}")
        
        self.umap_model = UMAP(
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            metric=self.metric,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            precomputed_knn=(fused_indices, fused_distances, None)
        )
        
        self.embedding_ = self.umap_model.fit_transform(self.processed_features_)
        
        if self.verbose:
            print("\n" + "="*60)
            print("训练完成！")
            print("="*60)
            print(f"嵌入形状: {self.embedding_.shape}")
        
        return self
    
    def fit_transform(
        self,
        X: Union[np.ndarray, List],
        y: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        训练模型并返回嵌入
        
        参数：
            X: 输入数据
            y: 标签（可选）
            
        返回：
            embedding: np.ndarray, shape (n_samples, n_components)
        """
        self.fit(X, y)
        return self.embedding_
    
    def transform(self, X: Union[np.ndarray, List]) -> np.ndarray:
        """
        转换新数据
        
        参数：
            X: 新数据
            
        返回：
            embedding: 新数据的嵌入
        """
        if self.feature_extractor is None:
            raise ValueError("模型未训练，请先调用fit方法")
        
        # 提取特征
        if isinstance(X, np.ndarray) and X.ndim == 2:
            features = X
        else:
            features = self.feature_extractor.extract_features(
                X,
                batch_size=32,
                show_progress=self.verbose
            )
        
        # 预处理
        processed_features = self.feature_preprocessor.transform(features)
        
        # 使用UMAP transform
        embedding = self.umap_model.transform(processed_features)
        
        return embedding
    
    def get_feature_info(self) -> Dict:
        """获取特征信息"""
        info = {
            'model_name': self.model_name,
            'original_dim': self.semantic_features_.shape[1] if self.semantic_features_ is not None else None,
            'processed_dim': self.processed_features_.shape[1] if self.processed_features_ is not None else None,
        }
        
        if self.feature_preprocessor is not None:
            info.update(self.feature_preprocessor.get_params())
        
        return info
    
    def get_graph_info(self) -> Dict:
        """获取图信息"""
        if self.multiscale_knn_builder is not None:
            return self.multiscale_knn_builder.get_graph_info()
        return {}
    
    def __repr__(self):
        return (
            f"SemanticUMAP(\n"
            f"  model_name='{self.model_name}',\n"
            f"  k_local={self.k_local},\n"
            f"  k_balance={self.k_balance},\n"
            f"  k_global={self.k_global},\n"
            f"  n_components={self.n_components},\n"
            f"  n_neighbors={self.n_neighbors}\n"
            f")"
        )
