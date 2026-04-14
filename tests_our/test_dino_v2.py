"""
测试DINO-v2特征提取 + 多尺度k-NN图融合
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from umap import UMAP
from umap.semantic.feature_extractor import FeatureExtractor
from umap.semantic.multiscale_knn import MultiScaleKNNBuilder
from umap.semantic.feature_preprocessor import FeaturePreprocessor

def generate_test_data(n_samples=500, img_size=28):
    """生成测试图像数据"""
    print("="*60)
    print("生成测试数据")
    print("="*60)
    
    np.random.seed(42)
    
    images = np.random.rand(n_samples, img_size, img_size, 3).astype(np.float32)
    
    for i in range(n_samples):
        digit = i % 10
        center = img_size // 2
        if digit < 5:
            images[i, center-3:center+3, center-3:center+3, 0] = 0.8 + 0.2 * np.random.rand()
        else:
            images[i, center-5:center+5, center-5:center+5, 1] = 0.8 + 0.2 * np.random.rand()
    
    labels = np.array([i % 10 for i in range(n_samples)])
    
    print(f"  图像形状: {images.shape}")
    print(f"  标签分布: {np.bincount(labels)}")
    
    return images, labels

def test_dino_v2_extraction(images):
    """测试DINO-v2特征提取"""
    print("\n" + "="*60)
    print("测试DINO-v2特征提取")
    print("="*60)
    
    extractor = FeatureExtractor(
        model_name='dino-v2-base',
        device='auto',
        freeze=True
    )
    
    start_time = time.time()
    features = extractor.extract_features(
        images,
        batch_size=32,
        show_progress=True
    )
    elapsed_time = time.time() - start_time
    
    print(f"\n特征提取完成!")
    print(f"  耗时: {elapsed_time:.2f}秒")
    print(f"  特征形状: {features.shape}")
    print(f"  特征范围: [{features.min():.4f}, {features.max():.4f}]")
    
    return features, elapsed_time

def test_multiscale_knn(features, n_neighbors=15):
    """测试多尺度k-NN图构建和融合"""
    print("\n" + "="*60)
    print("测试多尺度k-NN图构建")
    print("="*60)
    
    preprocessor = FeaturePreprocessor(
        normalize=True,
        denoise=False
    )
    processed_features = preprocessor.fit_transform(features)
    
    knn_builder = MultiScaleKNNBuilder(
        k_local=5,
        k_balance=15,
        k_global=50,
        metric='euclidean',
        similarity_threshold=0.0,
        verbose=True
    )
    
    multiscale_knn = knn_builder.build_multiscale_knn(processed_features)
    
    fused_indices, fused_distances = knn_builder.fuse_multiscale_graphs(
        n_samples=processed_features.shape[0],
        target_k=n_neighbors,
        weights={'local': 0.3, 'balance': 0.4, 'global': 0.3}
    )
    
    return processed_features, fused_indices, fused_distances

def test_umap_with_fused_graph(features, fused_indices, fused_distances, n_neighbors=15):
    """使用融合图进行UMAP降维"""
    print("\n" + "="*60)
    print("UMAP降维（使用融合图）")
    print("="*60)
    
    start_time = time.time()
    
    umap_model = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric='euclidean',
        random_state=42,
        verbose=True,
        precomputed_knn=(fused_indices, fused_distances, None)
    )
    
    embedding = umap_model.fit_transform(features)
    
    elapsed_time = time.time() - start_time
    
    print(f"\nUMAP降维完成!")
    print(f"  耗时: {elapsed_time:.2f}秒")
    print(f"  嵌入形状: {embedding.shape}")
    
    return embedding, elapsed_time

def visualize_result(embedding, labels, save_path=None):
    """可视化结果"""
    print("\n" + "="*60)
    print("生成可视化结果")
    print("="*60)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=labels,
        cmap='tab10',
        s=30,
        alpha=0.8
    )
    plt.title('SemanticUMAP with DINO-v2 Features', fontsize=14, fontweight='bold')
    plt.xlabel('Dimension 1', fontsize=12)
    plt.ylabel('Dimension 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.colorbar(scatter, label='Class')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  结果已保存至: {save_path}")
    
    plt.close()

def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("DINO-v2 + 多尺度k-NN图融合 测试")
    print("="*60)
    print("测试目标:")
    print("  1. 验证DINO-v2特征提取")
    print("  2. 验证多尺度k-NN图构建")
    print("  3. 验证图融合效果")
    print("  4. 验证UMAP降维")
    print("="*60)
    
    images, labels = generate_test_data(n_samples=500)
    
    features, extraction_time = test_dino_v2_extraction(images)
    
    processed_features, fused_indices, fused_distances = test_multiscale_knn(features)
    
    embedding, umap_time = test_umap_with_fused_graph(
        processed_features, fused_indices, fused_distances
    )
    
    save_path = os.path.join(os.path.dirname(__file__), 'dino_v2_test_result.png')
    visualize_result(embedding, labels, save_path)
    
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    print(f"  DINO-v2特征提取耗时: {extraction_time:.2f}秒")
    print(f"  UMAP降维耗时: {umap_time:.2f}秒")
    print(f"  总耗时: {extraction_time + umap_time:.2f}秒")
    print(f"  特征维度: {features.shape[1]}")
    print(f"  嵌入维度: {embedding.shape[1]}")
    
    print("\n" + "="*60)
    print("测试完成!")
    print("="*60)
    
    return {
        'features': features,
        'embedding': embedding,
        'labels': labels
    }

if __name__ == '__main__':
    results = main()
