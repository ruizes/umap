"""
Semantic UMAP 完整测试脚本

对比标准UMAP和SemanticUMAP在MNIST数据集上的效果
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from umap import UMAP

def load_mnist_subset(n_samples=1000, random_state=42):
    """加载MNIST数据集子集"""
    print("="*60)
    print("加载MNIST数据集")
    print("="*60)
    
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X, y = mnist.data, mnist.target.astype(int)
    
    np.random.seed(random_state)
    indices = np.random.choice(len(X), n_samples, replace=False)
    X_subset = X[indices]
    y_subset = y[indices]
    
    X_subset = X_subset / 255.0
    
    print(f"  数据形状: {X_subset.shape}")
    print(f"  标签分布: {np.bincount(y_subset)}")
    
    return X_subset, y_subset

def test_standard_umap(X, y, n_neighbors=15, min_dist=0.1):
    """测试标准UMAP"""
    print("\n" + "="*60)
    print("测试标准UMAP")
    print("="*60)
    
    start_time = time.time()
    
    umap_model = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric='euclidean',
        random_state=42,
        verbose=True
    )
    
    embedding = umap_model.fit_transform(X)
    
    elapsed_time = time.time() - start_time
    
    print(f"\n标准UMAP完成!")
    print(f"  耗时: {elapsed_time:.2f}秒")
    print(f"  嵌入形状: {embedding.shape}")
    
    return embedding, elapsed_time

def test_semantic_umap_with_features(X, y, n_neighbors=15, min_dist=0.1):
    """测试SemanticUMAP（使用多尺度k-NN图融合）"""
    print("\n" + "="*60)
    print("测试SemanticUMAP（多尺度k-NN图融合）")
    print("="*60)
    
    from umap.semantic.multiscale_knn import MultiScaleKNNBuilder
    from umap.semantic.feature_preprocessor import FeaturePreprocessor
    
    print("\n步骤1: 使用原始像素特征")
    semantic_features = X
    print(f"  特征形状: {semantic_features.shape}")
    
    print("\n步骤2: 特征预处理")
    preprocessor = FeaturePreprocessor(
        normalize=True,
        denoise=False
    )
    processed_features = preprocessor.fit_transform(semantic_features)
    print(f"  处理后特征形状: {processed_features.shape}")
    
    print("\n步骤3: 构建多尺度k-NN图")
    knn_builder = MultiScaleKNNBuilder(
        k_local=5,
        k_balance=15,
        k_global=50,
        metric='euclidean',
        similarity_threshold=0.0,
        verbose=True
    )
    
    start_time = time.time()
    
    multiscale_knn = knn_builder.build_multiscale_knn(processed_features)
    
    print("\n步骤4: 融合多尺度图")
    fused_indices, fused_distances = knn_builder.fuse_multiscale_graphs(
        n_samples=processed_features.shape[0],
        target_k=n_neighbors,
        weights={'local': 0.3, 'balance': 0.4, 'global': 0.3}
    )
    
    print("\n步骤5: UMAP降维（使用融合图）")
    umap_model = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric='euclidean',
        random_state=42,
        verbose=True,
        precomputed_knn=(fused_indices, fused_distances, None)
    )
    
    embedding = umap_model.fit_transform(processed_features)
    
    elapsed_time = time.time() - start_time
    
    print(f"\nSemanticUMAP完成!")
    print(f"  总耗时: {elapsed_time:.2f}秒")
    print(f"  嵌入形状: {embedding.shape}")
    
    return embedding, elapsed_time, {
        'semantic_features': semantic_features,
        'processed_features': processed_features,
        'multiscale_knn': multiscale_knn,
        'fused_indices': fused_indices,
        'fused_distances': fused_distances,
        'used_dino': False
    }

def visualize_results(embeddings_dict, y, save_path=None):
    """可视化结果"""
    print("\n" + "="*60)
    print("生成可视化结果")
    print("="*60)
    
    n_methods = len(embeddings_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=(7*n_methods, 6))
    
    if n_methods == 1:
        axes = [axes]
    
    for ax, (name, (embedding, _)) in zip(axes, embeddings_dict.items()):
        scatter = ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=y,
            cmap='tab10',
            s=5,
            alpha=0.8
        )
        ax.set_title(f'{name}', fontsize=14, fontweight='bold')
        ax.set_xlabel('维度1', fontsize=12)
        ax.set_ylabel('维度2', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('数字类别', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  结果已保存至: {save_path}")
    
    plt.close()

def calculate_clustering_metrics(embedding, y):
    """计算聚类评估指标"""
    from sklearn.metrics import silhouette_score, calinski_harabasz_score
    
    print("\n计算聚类评估指标:")
    
    sil_score = silhouette_score(embedding, y)
    print(f"  轮廓系数 (Silhouette Score): {sil_score:.4f}")
    
    ch_score = calinski_harabasz_score(embedding, y)
    print(f"  Calinski-Harabasz指数: {ch_score:.4f}")
    
    return {
        'silhouette_score': sil_score,
        'calinski_harabasz_score': ch_score
    }

def analyze_neighbor_quality(X, embedding, y, k=10):
    """分析近邻质量"""
    from sklearn.neighbors import NearestNeighbors
    
    print(f"\n分析近邻质量 (k={k}):")
    
    nbrs_original = NearestNeighbors(n_neighbors=k+1).fit(X)
    distances_orig, indices_orig = nbrs_original.kneighbors(X)
    
    nbrs_embedding = NearestNeighbors(n_neighbors=k+1).fit(embedding)
    distances_emb, indices_emb = nbrs_embedding.kneighbors(embedding)
    
    neighbor_preservation = []
    for i in range(len(X)):
        orig_neighbors = set(indices_orig[i][1:])
        emb_neighbors = set(indices_emb[i][1:])
        preservation = len(orig_neighbors & emb_neighbors) / k
        neighbor_preservation.append(preservation)
    
    avg_preservation = np.mean(neighbor_preservation)
    print(f"  平均近邻保持率: {avg_preservation:.4f}")
    
    label_consistency = []
    for i in range(len(X)):
        neighbor_labels = y[indices_emb[i][1:]]
        consistency = np.mean(neighbor_labels == y[i])
        label_consistency.append(consistency)
    
    avg_consistency = np.mean(label_consistency)
    print(f"  平均标签一致性: {avg_consistency:.4f}")
    
    return {
        'neighbor_preservation': avg_preservation,
        'label_consistency': avg_consistency
    }

def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("Semantic UMAP 完整测试")
    print("="*60)
    print("测试目标:")
    print("  1. 验证多尺度k-NN图构建")
    print("  2. 验证图融合效果")
    print("  3. 对比标准UMAP和SemanticUMAP")
    print("  4. 评估聚类质量")
    print("="*60)
    
    n_samples = 1000
    n_neighbors = 15
    min_dist = 0.1
    
    X, y = load_mnist_subset(n_samples=n_samples)
    
    results = {}
    
    standard_embedding, standard_time = test_standard_umap(
        X, y, n_neighbors=n_neighbors, min_dist=min_dist
    )
    results['标准UMAP'] = (standard_embedding, standard_time)
    
    semantic_embedding, semantic_time, semantic_info = test_semantic_umap_with_features(
        X, y, n_neighbors=n_neighbors, min_dist=min_dist
    )
    results['SemanticUMAP'] = (semantic_embedding, semantic_time)
    
    save_path = os.path.join(os.path.dirname(__file__), 'semantic_umap_comparison.png')
    visualize_results(results, y, save_path)
    
    print("\n" + "="*60)
    print("聚类质量评估")
    print("="*60)
    
    print("\n标准UMAP:")
    standard_metrics = calculate_clustering_metrics(standard_embedding, y)
    
    print("\nSemanticUMAP:")
    semantic_metrics = calculate_clustering_metrics(semantic_embedding, y)
    
    print("\n" + "="*60)
    print("近邻质量分析")
    print("="*60)
    
    print("\n标准UMAP:")
    standard_neighbor = analyze_neighbor_quality(X, standard_embedding, y)
    
    print("\nSemanticUMAP:")
    semantic_neighbor = analyze_neighbor_quality(
        semantic_info['processed_features'],
        semantic_embedding,
        y
    )
    
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    
    print(f"\n运行时间:")
    print(f"  标准UMAP: {standard_time:.2f}秒")
    print(f"  SemanticUMAP: {semantic_time:.2f}秒")
    
    print(f"\n轮廓系数 (越高越好):")
    print(f"  标准UMAP: {standard_metrics['silhouette_score']:.4f}")
    print(f"  SemanticUMAP: {semantic_metrics['silhouette_score']:.4f}")
    improvement = (semantic_metrics['silhouette_score'] - standard_metrics['silhouette_score']) / standard_metrics['silhouette_score'] * 100
    print(f"  提升: {improvement:+.2f}%")
    
    print(f"\nCalinski-Harabasz指数 (越高越好):")
    print(f"  标准UMAP: {standard_metrics['calinski_harabasz_score']:.4f}")
    print(f"  SemanticUMAP: {semantic_metrics['calinski_harabasz_score']:.4f}")
    improvement = (semantic_metrics['calinski_harabasz_score'] - standard_metrics['calinski_harabasz_score']) / standard_metrics['calinski_harabasz_score'] * 100
    print(f"  提升: {improvement:+.2f}%")
    
    print(f"\n标签一致性 (越高越好):")
    print(f"  标准UMAP: {standard_neighbor['label_consistency']:.4f}")
    print(f"  SemanticUMAP: {semantic_neighbor['label_consistency']:.4f}")
    improvement = (semantic_neighbor['label_consistency'] - standard_neighbor['label_consistency']) / standard_neighbor['label_consistency'] * 100
    print(f"  提升: {improvement:+.2f}%")
    
    print("\n" + "="*60)
    print("测试完成!")
    print("="*60)
    
    return {
        'standard_embedding': standard_embedding,
        'semantic_embedding': semantic_embedding,
        'standard_metrics': standard_metrics,
        'semantic_metrics': semantic_metrics,
        'standard_neighbor': standard_neighbor,
        'semantic_neighbor': semantic_neighbor
    }

if __name__ == '__main__':
    results = main()
