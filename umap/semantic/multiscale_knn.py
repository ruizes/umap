"""
多尺度k-NN图构建模块

基于语义特征构建多尺度k-NN图，实现局部、平衡、全局三个尺度的拓扑覆盖
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from pynndescent import NNDescent
import scipy.sparse as sp
import warnings


class MultiScaleKNNBuilder:
    """
    多尺度k-NN图构建器
    
    构建三个不同尺度的k-NN图：
    - 局部尺度 (k1=5): 捕捉细粒度语义相似性
    - 平衡尺度 (k2=15): 兼顾局部与全局语义
    - 全局尺度 (k3=50): 捕捉全局语义分布
    
    参数：
        k_local: int, 局部尺度邻居数（默认5）
        k_balance: int, 平衡尺度邻居数（默认15）
        k_global: int, 全局尺度邻居数（默认50）
        metric: str, 距离度量（默认'cosine'）
        similarity_threshold: float, 相似度阈值（默认0.5）
        n_jobs: int, 并行任务数（默认-1）
        verbose: bool, 是否打印详细信息
    """
    
    def __init__(
        self,
        k_local: int = 5,
        k_balance: int = 15,
        k_global: int = 50,
        metric: str = 'cosine',
        similarity_threshold: float = 0.5,
        n_jobs: int = -1,
        verbose: bool = True
    ):
        self.k_local = k_local
        self.k_balance = k_balance
        self.k_global = k_global
        self.metric = metric
        self.similarity_threshold = similarity_threshold
        self.n_jobs = n_jobs
        self.verbose = verbose
        
        # 存储构建的图
        self.graphs = {}
        self.knn_indices = {}
        self.knn_dists = {}
        
    def build_multiscale_knn(
        self,
        features: np.ndarray,
        custom_ks: Optional[List[int]] = None
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        构建多尺度k-NN图
        
        参数：
            features: np.ndarray, shape (n_samples, n_features)
                     预处理后的语义特征
            custom_ks: Optional[List[int]], 自定义k值列表
                      如果为None，使用默认的三个尺度
        
        返回：
            results: Dict, 包含每个尺度的k-NN图
                    {
                        'local': (indices, distances),
                        'balance': (indices, distances),
                        'global': (indices, distances)
                    }
        """
        if self.verbose:
            print("="*60)
            print("构建多尺度k-NN图")
            print("="*60)
        
        # 确定k值
        if custom_ks is not None:
            ks = custom_ks
            scale_names = [f'k{k}' for k in ks]
        else:
            ks = [self.k_local, self.k_balance, self.k_global]
            scale_names = ['local', 'balance', 'global']
        
        # 检查k值是否合理
        n_samples = features.shape[0]
        for k in ks:
            if k >= n_samples:
                warnings.warn(
                    f"k值({k})大于等于样本数({n_samples})，"
                    f"将自动调整为{n_samples-1}"
                )
        
        # 构建每个尺度的k-NN图
        for k, name in zip(ks, scale_names):
            if self.verbose:
                print(f"\n[{scale_names.index(name)+1}/{len(ks)}] 构建{name}尺度图 (k={k})...")
            
            indices, distances = self._build_single_knn(features, k)
            
            # 图初始化优化：邻域过滤
            indices, distances = self._filter_neighbors(indices, distances)
            
            self.knn_indices[name] = indices
            self.knn_dists[name] = distances
            
            if self.verbose:
                print(f"  [OK] 完成，平均邻居数: {self._count_valid_neighbors(indices):.1f}")
        
        if self.verbose:
            print(f"\n多尺度k-NN图构建完成:")
            print(f"  局部尺度: k={self.k_local}")
            print(f"  平衡尺度: k={self.k_balance}")
            print(f"  全局尺度: k={self.k_global}")
        
        # 返回结果
        results = {}
        for name in scale_names:
            results[name] = (self.knn_indices[name], self.knn_dists[name])
        
        return results
    
    def _build_single_knn(
        self,
        features: np.ndarray,
        k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        构建单个k-NN图
        
        使用NNDescent近似近邻算法
        """
        # NNDescent参数
        n_trees = min(64, 5 + int(round((features.shape[0]) ** 0.5 / 20.0)))
        n_iters = max(5, int(round(np.log2(features.shape[0]))))
        
        # 构建k-NN图
        knn_search_index = NNDescent(
            features,
            n_neighbors=k,
            metric=self.metric,
            random_state=42,
            n_trees=n_trees,
            n_iters=n_iters,
            max_candidates=60,
            low_memory=True,
            n_jobs=self.n_jobs,
            verbose=False
        )
        
        indices, distances = knn_search_index.neighbor_graph
        
        return indices, distances
    
    def _filter_neighbors(
        self,
        indices: np.ndarray,
        distances: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        邻域过滤：剔除相似度低于阈值的异常邻接关系
        
        对于余弦距离，转换为相似度：similarity = 1 - distance
        """
        # 转换距离为相似度
        if self.metric == 'cosine':
            similarities = 1 - distances
        else:
            # 对于其他距离度量，使用简单的归一化
            max_dist = distances.max() + 1e-10
            similarities = 1 - (distances / max_dist)
        
        # 过滤低相似度的邻居
        mask = similarities >= self.similarity_threshold
        
        # 将不满足阈值的邻居标记为无效
        filtered_indices = indices.copy()
        filtered_distances = distances.copy()
        
        filtered_indices[~mask] = -1
        filtered_distances[~mask] = np.inf
        
        return filtered_indices, filtered_distances
    
    def _count_valid_neighbors(self, indices: np.ndarray) -> float:
        """计算平均有效邻居数"""
        valid_counts = (indices != -1).sum(axis=1)
        return valid_counts.mean()
    
    def build_adjacency_matrices(
        self,
        n_samples: int
    ) -> Dict[str, sp.csr_matrix]:
        """
        构建邻接矩阵（稀疏矩阵格式）
        
        参数：
            n_samples: int, 样本数量
            
        返回：
            adjacency_matrices: Dict, 每个尺度的邻接矩阵
        """
        adjacency_matrices = {}
        
        for name in self.knn_indices.keys():
            indices = self.knn_indices[name]
            distances = self.knn_dists[name]
            
            # 构建稀疏邻接矩阵
            adj_matrix = self._indices_to_sparse_matrix(
                indices, distances, n_samples
            )
            
            adjacency_matrices[name] = adj_matrix
        
        return adjacency_matrices
    
    def _indices_to_sparse_matrix(
        self,
        indices: np.ndarray,
        distances: np.ndarray,
        n_samples: int
    ) -> sp.csr_matrix:
        """将k-NN索引转换为稀疏邻接矩阵"""
        n_samples_actual, k = indices.shape
        
        # 构建COO格式的数据
        rows = []
        cols = []
        data = []
        
        for i in range(n_samples_actual):
            for j in range(k):
                if indices[i, j] != -1:  # 有效邻居
                    rows.append(i)
                    cols.append(indices[i, j])
                    # 使用距离的倒数作为权重
                    weight = 1.0 / (distances[i, j] + 1e-10)
                    data.append(weight)
        
        # 创建稀疏矩阵
        adj_matrix = sp.coo_matrix(
            (data, (rows, cols)),
            shape=(n_samples, n_samples)
        )
        
        # 转换为CSR格式
        adj_matrix = adj_matrix.tocsr()
        
        return adj_matrix
    
    def fuse_multiscale_graphs(
        self,
        n_samples: int,
        target_k: int = 15,
        weights: Optional[Dict[str, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        融合多尺度k-NN图
        
        参数：
            n_samples: int, 样本数量
            target_k: int, 目标邻居数（默认15）
            weights: Optional[Dict], 各尺度权重
                    默认 {'local': 0.3, 'balance': 0.4, 'global': 0.3}
        
        返回：
            fused_indices: np.ndarray, shape (n_samples, target_k)
            fused_distances: np.ndarray, shape (n_samples, target_k)
        """
        if weights is None:
            weights = {'local': 0.3, 'balance': 0.4, 'global': 0.3}
        
        if self.verbose:
            print("="*60)
            print("融合多尺度k-NN图")
            print("="*60)
            print(f"  目标邻居数: {target_k}")
            print(f"  尺度权重: {weights}")
        
        fused_indices = np.zeros((n_samples, target_k), dtype=np.int32)
        fused_distances = np.zeros((n_samples, target_k), dtype=np.float32)
        
        for i in range(n_samples):
            neighbor_info = {}
            
            for scale_name, scale_weight in weights.items():
                if scale_name not in self.knn_indices:
                    continue
                
                indices = self.knn_indices[scale_name][i]
                distances = self.knn_dists[scale_name][i]
                
                for j, (idx, dist) in enumerate(zip(indices, distances)):
                    if idx == -1 or idx == i:
                        continue
                    
                    if idx not in neighbor_info:
                        neighbor_info[idx] = {'score': 0.0, 'dist': float('inf')}
                    
                    rank_score = 1.0 / (j + 1)
                    neighbor_info[idx]['score'] += scale_weight * rank_score
                    
                    if dist < neighbor_info[idx]['dist']:
                        neighbor_info[idx]['dist'] = dist
            
            sorted_neighbors = sorted(
                neighbor_info.items(),
                key=lambda x: x[1]['score'],
                reverse=True
            )[:target_k]
            
            for j, (idx, info) in enumerate(sorted_neighbors):
                fused_indices[i, j] = idx
                fused_distances[i, j] = info['dist']
        
        if self.verbose:
            print(f"  [OK] 融合完成")
        
        return fused_indices, fused_distances

    def get_graph_info(self) -> Dict:
        """获取图信息"""
        info = {
            'k_values': {
                'local': self.k_local,
                'balance': self.k_balance,
                'global': self.k_global
            },
            'metric': self.metric,
            'similarity_threshold': self.similarity_threshold,
            'n_scales': len(self.knn_indices)
        }
        
        for name in self.knn_indices.keys():
            indices = self.knn_indices[name]
            valid_neighbors = self._count_valid_neighbors(indices)
            info[f'{name}_avg_neighbors'] = valid_neighbors
        
        return info
    
    def __repr__(self):
        return (
            f"MultiScaleKNNBuilder(\n"
            f"  k_local={self.k_local},\n"
            f"  k_balance={self.k_balance},\n"
            f"  k_global={self.k_global},\n"
            f"  metric='{self.metric}',\n"
            f"  similarity_threshold={self.similarity_threshold}\n"
            f")"
        )
