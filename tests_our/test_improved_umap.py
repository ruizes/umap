"""
改进后UMAP的kNN分类准确性测试
按照UMAP论文评估方法：在降维后的空间训练kNN分类器(k=100)
对比标准UMAP和SemanticUMAP
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings('ignore')

import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

try:
    from sklearn.datasets import fetch_openml
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.decomposition import PCA
    import umap
except ImportError as e:
    print(f"Import Error: {e}")
    exit(1)

from umap.semantic.multiscale_knn import MultiScaleKNNBuilder
from umap.semantic.feature_preprocessor import FeaturePreprocessor


class ImprovedUMAPTester:
    """改进后UMAP测试类"""
    
    def __init__(self, output_dir="tests_our"):
        self.output_dir = output_dir
        self.results = []
        
    def load_mnist(self, n_samples=None, random_state=42, test_size=0.2):
        """加载MNIST数据集"""
        print("="*60)
        print("Loading MNIST Dataset...")
        print("="*60)
        
        mnist = fetch_openml('mnist_784', version=1, parser='auto', as_frame=False)
        X = mnist.data.astype(np.float32)
        y = mnist.target.astype(int)
        
        if n_samples and n_samples < len(X):
            print(f"Sampling {n_samples} samples...")
            np.random.seed(random_state)
            indices = np.random.choice(len(X), n_samples, replace=False)
            X = X[indices]
            y = y[indices]
        
        X = X / 255.0
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"[OK] Data loaded!")
        print(f"  Training: {X_train.shape[0]} samples")
        print(f"  Test: {X_test.shape[0]} samples")
        print(f"  Dimensions: {X_train.shape[1]}")
        
        return X_train, X_test, y_train, y_test
    
    def evaluate_method(self, X_train, X_test, y_train, y_test, method_name, 
                        embedding_func, knn_k=100):
        """评估单个方法"""
        print(f"\n{'='*60}")
        print(f"Evaluating: {method_name}")
        print(f"{'='*60}")
        print(f"  kNN k={knn_k}")
        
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
        total_time = time.time() - start_time
        
        print(f"\n  Results:")
        print(f"    Embedding time: {embed_time:.2f}s")
        print(f"    kNN time: {knn_time:.2f}s")
        print(f"    Total time: {total_time:.2f}s")
        print(f"    Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"    F1 Score: {f1:.4f}")
        
        return {
            'method_name': method_name,
            'knn_k': knn_k,
            'embedding_dim': emb_train.shape[1],
            'embed_time_seconds': round(embed_time, 2),
            'knn_time_seconds': round(knn_time, 2),
            'total_time_seconds': round(total_time, 2),
            'accuracy': round(accuracy, 4),
            'accuracy_percent': round(accuracy * 100, 2),
            'f1_score': round(f1, 4)
        }
    
    def run_tests(self, X_train, X_test, y_train, y_test, knn_k=100):
        """运行所有测试"""
        print("\n" + "="*60)
        print("Running Comparison Tests")
        print("="*60)
        
        results = []
        
        # 1. Baseline (原始784维)
        print("\n" + "-"*60)
        print("1. Baseline (784D)")
        print("-"*60)
        result = self.evaluate_method(
            X_train, X_test, y_train, y_test,
            "Baseline (784D)",
            lambda train, test: (train, test),
            knn_k=knn_k
        )
        results.append(result)
        
        # 2. PCA对比
        for n_comp in [2, 10, 50]:
            print(f"\n" + "-"*60)
            print(f"2.{n_comp}. PCA-{n_comp}D")
            print("-"*60)
            
            def pca_embed(train, test, n=n_comp):
                from sklearn.decomposition import PCA
                pca = PCA(n_components=n, random_state=42)
                return pca.fit_transform(train), pca.transform(test)
            
            result = self.evaluate_method(
                X_train, X_test, y_train, y_test,
                f"PCA-{n_comp}D", pca_embed, knn_k=knn_k
            )
            results.append(result)
        
        # 3. 标准UMAP对比
        for n_comp in [2, 10, 50]:
            print(f"\n" + "-"*60)
            print(f"3.{n_comp}. Standard UMAP-{n_comp}D")
            print("-"*60)
            
            def umap_embed(train, test, n=n_comp):
                model = umap.UMAP(
                    n_neighbors=15, n_components=n,
                    min_dist=0.1, metric='euclidean',
                    random_state=42, verbose=False
                )
                return model.fit_transform(train), model.transform(test)
            
            result = self.evaluate_method(
                X_train, X_test, y_train, y_test,
                f"UMAP-{n_comp}D", umap_embed, knn_k=knn_k
            )
            results.append(result)
        
        # 4. SemanticUMAP (改进方法)
        for n_comp in [2, 10, 50]:
            print(f"\n" + "-"*60)
            print(f"4.{n_comp}. SemanticUMAP-{n_comp}D (Improved)")
            print("-"*60)
            
            def semantic_umap_embed(train, test, n=n_comp):
                preprocessor = FeaturePreprocessor(normalize=True, denoise=False)
                train_processed = preprocessor.fit_transform(train)
                test_processed = preprocessor.transform(test)
                
                knn_builder = MultiScaleKNNBuilder(
                    k_local=5, k_balance=15, k_global=50,
                    metric='euclidean', similarity_threshold=0.0,
                    verbose=False
                )
                
                knn_builder.build_multiscale_knn(train_processed)
                fused_indices, fused_distances = knn_builder.fuse_multiscale_graphs(
                    n_samples=train_processed.shape[0],
                    target_k=15,
                    weights={'local': 0.3, 'balance': 0.4, 'global': 0.3}
                )
                
                model = umap.UMAP(
                    n_neighbors=15, n_components=n,
                    min_dist=0.1, metric='euclidean',
                    random_state=42, verbose=False,
                    precomputed_knn=(fused_indices, fused_distances, None)
                )
                train_emb = model.fit_transform(train_processed)
                test_emb = model.transform(test_processed)
                
                return train_emb, test_emb
            
            result = self.evaluate_method(
                X_train, X_test, y_train, y_test,
                f"SemanticUMAP-{n_comp}D", semantic_umap_embed, knn_k=knn_k
            )
            results.append(result)
        
        self.results = results
        return results
    
    def visualize_results(self, save_plots=True):
        """可视化结果"""
        print("\n" + "="*60)
        print("Generating Visualization")
        print("="*60)
        
        names = [r['method_name'] for r in self.results]
        accuracies = [r['accuracy'] for r in self.results]
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(names))
        colors = []
        for name in names:
            if 'Baseline' in name:
                colors.append('gray')
            elif 'PCA' in name:
                colors.append('coral')
            elif 'SemanticUMAP' in name:
                colors.append('green')
            else:
                colors.append('steelblue')
        
        bars = ax.bar(x, [a * 100 for a in accuracies], 
                      color=colors, alpha=0.8)
        
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_xlabel('Method', fontsize=12)
        ax.set_title(f'kNN Classification Accuracy (k={self.results[0]["knn_k"]})', 
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
        ax.set_ylim([0, 100])
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.annotate(f'{acc*100:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
        
        legend_elements = [
            plt.Rectangle((0,0),1,1, facecolor='gray', label='Baseline'),
            plt.Rectangle((0,0),1,1, facecolor='coral', label='PCA'),
            plt.Rectangle((0,0),1,1, facecolor='steelblue', label='UMAP'),
            plt.Rectangle((0,0),1,1, facecolor='green', label='SemanticUMAP (Improved)')
        ]
        ax.legend(handles=legend_elements, loc='lower right')
        
        plt.tight_layout()
        
        if save_plots:
            plot_path = f"{self.output_dir}/improved_umap_comparison.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"  [OK] Saved: {plot_path}")
        
        plt.close()
    
    def generate_report(self):
        """生成报告"""
        print("\n" + "="*60)
        print("Generating Report")
        print("="*60)
        
        def convert_to_native(obj):
            if isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        json_path = f"{self.output_dir}/improved_umap_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(convert_to_native(self.results), f, indent=2)
        print(f"  [OK] JSON: {json_path}")
        
        md_path = f"{self.output_dir}/improved_umap_report.md"
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write("# Improved UMAP Test Report\n\n")
            f.write(f"**Time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Test Configuration\n")
            f.write(f"- **kNN k**: {self.results[0]['knn_k']}\n")
            f.write(f"- **Dataset**: MNIST\n")
            f.write(f"- **Split**: 80%/20%\n\n")
            
            f.write("## Results\n\n")
            f.write("| Method | Dim | Accuracy | F1 | Time |\n")
            f.write("|--------|-----|----------|-----|------|\n")
            
            for r in sorted(self.results, key=lambda x: x['accuracy'], reverse=True):
                f.write(f"| {r['method_name']} | {r['embedding_dim']}D | "
                       f"{r['accuracy_percent']:.2f}% | {r['f1_score']:.4f} | "
                       f"{r['total_time_seconds']:.2f}s |\n")
            
            f.write("\n## Analysis\n\n")
            
            baseline = next((r for r in self.results if 'Baseline' in r['method_name']), None)
            umap_results = {r['method_name']: r for r in self.results if 'UMAP' in r['method_name'] and 'Semantic' not in r['method_name']}
            semantic_results = {r['method_name']: r for r in self.results if 'SemanticUMAP' in r['method_name']}
            
            if baseline:
                f.write("### vs Baseline (784D)\n\n")
                for r in sorted(self.results, key=lambda x: x['accuracy'], reverse=True):
                    if r['method_name'] != baseline['method_name']:
                        diff = r['accuracy'] - baseline['accuracy']
                        sign = "+" if diff >= 0 else ""
                        f.write(f"- {r['method_name']}: {sign}{diff*100:.2f}%\n")
            
            f.write("\n### UMAP vs SemanticUMAP\n\n")
            for dim in [2, 10, 50]:
                umap_key = f"UMAP-{dim}D"
                sem_key = f"SemanticUMAP-{dim}D"
                if umap_key in umap_results and sem_key in semantic_results:
                    diff = semantic_results[sem_key]['accuracy'] - umap_results[umap_key]['accuracy']
                    sign = "+" if diff >= 0 else ""
                    f.write(f"- {dim}D: SemanticUMAP {sign}{diff*100:.2f}% vs UMAP\n")
        
        print(f"  [OK] Report: {md_path}")
        
        print("\n" + "="*60)
        print("Summary")
        print("="*60)
        
        sorted_results = sorted(self.results, key=lambda x: x['accuracy'], reverse=True)
        print(f"\nRanked by Accuracy (k={self.results[0]['knn_k']}):\n")
        for i, r in enumerate(sorted_results, 1):
            print(f"  {i}. {r['method_name']}: {r['accuracy_percent']:.2f}%")


def main():
    """主函数"""
    print("\n" + "="*60)
    print("Improved UMAP kNN Classification Test")
    print("="*60)
    print("Method: kNN classifier on embedded space")
    print("Evaluation: Train/Test split (80%/20%)")
    print("kNN k=100")
    print("="*60)
    
    tester = ImprovedUMAPTester(output_dir="tests_our")
    
    X_train, X_test, y_train, y_test = tester.load_mnist(n_samples=10000, random_state=42)
    
    results = tester.run_tests(X_train, X_test, y_train, y_test, knn_k=100)
    
    tester.visualize_results()
    
    tester.generate_report()
    
    print("\n" + "="*60)
    print("Test Complete!")
    print("="*60)
    print(f"\nOutput:")
    print(f"  - tests_our/improved_umap_results.json")
    print(f"  - tests_our/improved_umap_report.md")
    print(f"  - tests_our/improved_umap_comparison.png")


if __name__ == "__main__":
    main()
