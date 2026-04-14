"""
Semantic UMAP 测试脚本

测试改进后的UMAP在图像数据上的效果
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import time

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from sklearn.datasets import fetch_openml
    from sklearn.manifold import trustworthiness
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from umap import UMAP
    from umap.semantic import SemanticUMAP
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保已安装所有依赖")
    sys.exit(1)


def test_semantic_umap_simple():
    """
    简化测试：使用预提取的特征测试SemanticUMAP
    （不依赖PyTorch，快速验证核心逻辑）
    """
    print("\n" + "="*60)
    print("Semantic UMAP 简化测试")
    print("="*60)
    
    # 生成模拟特征数据
    print("\n生成模拟特征数据...")
    np.random.seed(42)
    n_samples = 1000
    n_features = 768  # 模拟DINO-v2特征维度
    
    # 创建3个类别的模拟数据
    features_list = []
    labels_list = []
    
    for i in range(3):
        center = np.random.randn(n_features)
        features = center + np.random.randn(n_samples // 3, n_features) * 0.5
        features_list.append(features)
        labels_list.append(np.full(n_samples // 3, i))
    
    features = np.vstack(features_list)
    labels = np.concatenate(labels_list)
    
    print(f"  特征形状: {features.shape}")
    print(f"  标签形状: {labels.shape}")
    
    # 测试SemanticUMAP
    print("\n测试SemanticUMAP...")
    
    try:
        semantic_umap = SemanticUMAP(
            # 特征预处理参数
            normalize_features=True,
            denoise_features=True,
            use_pca=False,  # 暂不使用PCA
            
            # 多尺度k-NN参数
            k_local=5,
            k_balance=15,
            k_global=50,
            
            # UMAP参数
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            random_state=42,
            
            verbose=True
        )
        
        # 训练（使用预提取的特征）
        start_time = time.time()
        embedding = semantic_umap.fit_transform(features)
        elapsed_time = time.time() - start_time
        
        print(f"\n✓ SemanticUMAP训练完成")
        print(f"  时间: {elapsed_time:.2f}秒")
        print(f"  嵌入形状: {embedding.shape}")
        
        # 计算质量指标
        trust = trustworthiness(features, embedding, n_neighbors=15)
        clusters = KMeans(n_clusters=3, random_state=42).fit_predict(embedding)
        ari = adjusted_rand_score(labels, clusters)
        silhouette = silhouette_score(embedding, labels)
        
        print(f"\n质量指标:")
        print(f"  可信度: {trust:.4f}")
        print(f"  ARI: {ari:.4f}")
        print(f"  轮廓系数: {silhouette:.4f}")
        
        # 可视化
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(
            embedding[:, 0], embedding[:, 1],
            c=labels, cmap='viridis', s=20, alpha=0.6
        )
        plt.colorbar(scatter, label='Class')
        plt.title('Semantic UMAP Embedding (Simulated Features)')
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.tight_layout()
        plt.savefig('tests_our/semantic_umap_test.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ 可视化结果已保存: tests_our/semantic_umap_test.png")
        plt.close()
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_standard_umap_baseline():
    """
    标准UMAP基线测试
    """
    print("\n" + "="*60)
    print("标准UMAP基线测试")
    print("="*60)
    
    # 生成相同的数据
    print("\n生成模拟特征数据...")
    np.random.seed(42)
    n_samples = 1000
    n_features = 768
    
    features_list = []
    labels_list = []
    
    for i in range(3):
        center = np.random.randn(n_features)
        features = center + np.random.randn(n_samples // 3, n_features) * 0.5
        features_list.append(features)
        labels_list.append(np.full(n_samples // 3, i))
    
    features = np.vstack(features_list)
    labels = np.concatenate(labels_list)
    
    # 测试标准UMAP
    print("\n测试标准UMAP...")
    
    try:
        standard_umap = UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            random_state=42,
            verbose=True
        )
        
        start_time = time.time()
        embedding = standard_umap.fit_transform(features)
        elapsed_time = time.time() - start_time
        
        print(f"\n✓ 标准UMAP训练完成")
        print(f"  时间: {elapsed_time:.2f}秒")
        print(f"  嵌入形状: {embedding.shape}")
        
        # 计算质量指标
        trust = trustworthiness(features, embedding, n_neighbors=15)
        clusters = KMeans(n_clusters=3, random_state=42).fit_predict(embedding)
        ari = adjusted_rand_score(labels, clusters)
        silhouette = silhouette_score(embedding, labels)
        
        print(f"\n质量指标:")
        print(f"  可信度: {trust:.4f}")
        print(f"  ARI: {ari:.4f}")
        print(f"  轮廓系数: {silhouette:.4f}")
        
        # 可视化
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(
            embedding[:, 0], embedding[:, 1],
            c=labels, cmap='viridis', s=20, alpha=0.6
        )
        plt.colorbar(scatter, label='Class')
        plt.title('Standard UMAP Embedding (Baseline)')
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.tight_layout()
        plt.savefig('tests_our/standard_umap_baseline.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ 可视化结果已保存: tests_our/standard_umap_baseline.png")
        plt.close()
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("Semantic UMAP 测试程序")
    print("="*60)
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 创建输出目录
    os.makedirs('tests_our', exist_ok=True)
    
    # 测试1: 标准UMAP基线
    baseline_success = test_standard_umap_baseline()
    
    # 测试2: SemanticUMAP
    semantic_success = test_semantic_umap_simple()
    
    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    print(f"标准UMAP基线: {'✓ 通过' if baseline_success else '✗ 失败'}")
    print(f"SemanticUMAP: {'✓ 通过' if semantic_success else '✗ 失败'}")
    
    if baseline_success and semantic_success:
        print("\n✓ 所有测试通过！")
        print("\n生成的文件:")
        print("  - tests_our/standard_umap_baseline.png")
        print("  - tests_our/semantic_umap_test.png")
    else:
        print("\n✗ 部分测试失败，请检查错误信息")


if __name__ == "__main__":
    main()
