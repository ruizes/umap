"""
UMAP MNIST 数据集测试脚本
通过在降维后的空间训练kNN分类器测试分类准确性来评估UMAP性能
使用训练集/测试集划分，k=100
"""

import sys
import io

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

try:
    from sklearn.datasets import fetch_openml
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.decomposition import PCA
    import umap
except ImportError as e:
    print(f"Import Error: {e}")
    print("Please install dependencies: pip install umap-learn scikit-learn matplotlib")
    exit(1)


class UMAPMNISTTester:
    """UMAP MNIST Test Class - Using kNN classifier"""
    
    def __init__(self, output_dir="tests_our"):
        self.output_dir = output_dir
        self.results = []
        
    def load_mnist(self, n_samples=None, random_state=42, test_size=0.2):
        """Load MNIST dataset and split into train/test"""
        print("="*60)
        print("Loading MNIST Dataset...")
        print("="*60)
        
        try:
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
            
            print(f"[OK] Data loaded successfully!")
            print(f"  Training set: {X_train.shape[0]} samples")
            print(f"  Test set: {X_test.shape[0]} samples")
            print(f"  Feature dimension: {X_train.shape[1]}")
            print(f"  Number of classes: {len(np.unique(y))}")
            
            return X_train, X_test, y_train, y_test
            
        except Exception as e:
            print(f"[ERROR] Failed to load MNIST: {e}")
            raise
    
    def evaluate_method(self, X_train, X_test, y_train, y_test, method_name, 
                        embedding_func, knn_k=100):
        """
        Evaluate a dimensionality reduction method with kNN classifier
        
        Parameters:
            X_train, X_test: Training and test features
            y_train, y_test: Training and test labels
            method_name: Name of the method
            embedding_func: Function that takes X_train, X_test and returns embeddings
            knn_k: Number of neighbors for kNN classifier
        """
        print(f"\n{'='*60}")
        print(f"Evaluating: {method_name}")
        print(f"{'='*60}")
        print(f"  kNN neighbors: k={knn_k}")
        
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
    
    def run_comparison_tests(self, X_train, X_test, y_train, y_test, knn_k=100):
        """Run comparison tests with different dimensionality reduction methods"""
        print("\n" + "="*60)
        print("Running Comparison Tests")
        print("="*60)
        print(f"Methods: Baseline, PCA, UMAP")
        print(f"kNN neighbors: k={knn_k}")
        print("="*60)
        
        methods = []
        
        print("\n" + "-"*60)
        print("Method 1: Baseline (Original 784D space)")
        print("-"*60)
        result = self.evaluate_method(
            X_train, X_test, y_train, y_test, "Baseline (784D)",
            lambda train, test: (train, test),
            knn_k=knn_k
        )
        methods.append(result)
        
        print("\n" + "-"*60)
        print("Method 2: PCA-2D")
        print("-"*60)
        def pca_2d(train, test):
            pca = PCA(n_components=2, random_state=42)
            train_emb = pca.fit_transform(train)
            test_emb = pca.transform(test)
            return train_emb, test_emb
        result = self.evaluate_method(
            X_train, X_test, y_train, y_test, "PCA-2D", pca_2d, knn_k=knn_k
        )
        methods.append(result)
        
        print("\n" + "-"*60)
        print("Method 3: PCA-10D")
        print("-"*60)
        def pca_10d(train, test):
            pca = PCA(n_components=10, random_state=42)
            train_emb = pca.fit_transform(train)
            test_emb = pca.transform(test)
            return train_emb, test_emb
        result = self.evaluate_method(
            X_train, X_test, y_train, y_test, "PCA-10D", pca_10d, knn_k=knn_k
        )
        methods.append(result)
        
        print("\n" + "-"*60)
        print("Method 4: PCA-50D")
        print("-"*60)
        def pca_50d(train, test):
            pca = PCA(n_components=50, random_state=42)
            train_emb = pca.fit_transform(train)
            test_emb = pca.transform(test)
            return train_emb, test_emb
        result = self.evaluate_method(
            X_train, X_test, y_train, y_test, "PCA-50D", pca_50d, knn_k=knn_k
        )
        methods.append(result)
        
        umap_configs = [
            ("UMAP-2D (n_neighbors=15)", {'n_neighbors': 15, 'n_components': 2, 'min_dist': 0.1, 'metric': 'euclidean', 'random_state': 42}),
            ("UMAP-2D (n_neighbors=50)", {'n_neighbors': 50, 'n_components': 2, 'min_dist': 0.1, 'metric': 'euclidean', 'random_state': 42}),
            ("UMAP-10D", {'n_neighbors': 15, 'n_components': 10, 'min_dist': 0.1, 'metric': 'euclidean', 'random_state': 42}),
            ("UMAP-30D", {'n_neighbors': 15, 'n_components': 30, 'min_dist': 0.1, 'metric': 'euclidean', 'random_state': 42}),
            ("UMAP-50D", {'n_neighbors': 15, 'n_components': 50, 'min_dist': 0.1, 'metric': 'euclidean', 'random_state': 42}),
        ]
        
        for name, config in umap_configs:
            print(f"\n" + "-"*60)
            print(f"Method: {name}")
            print("-"*60)
            
            def umap_embed(train, test, cfg=config):
                model = umap.UMAP(**cfg)
                train_emb = model.fit_transform(train)
                test_emb = model.transform(test)
                return train_emb, test_emb
            
            result = self.evaluate_method(
                X_train, X_test, y_train, y_test, name, umap_embed, knn_k=knn_k
            )
            methods.append(result)
        
        self.results = methods
        return methods
    
    def visualize_results(self, save_plots=True):
        """Visualize comparison results"""
        print("\n" + "="*60)
        print("Generating Visualization")
        print("="*60)
        
        names = [r['method_name'] for r in self.results]
        accuracies = [r['accuracy'] for r in self.results]
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(names))
        width = 0.6
        
        bars = ax.bar(x, [a * 100 for a in accuracies], width, alpha=0.8, color='steelblue')
        
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_xlabel('Method', fontsize=12)
        ax.set_title(f'kNN Classification Accuracy (k={self.results[0]["knn_k"]})', 
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=10)
        ax.set_ylim([0, 100])
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.annotate(f'{acc*100:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_plots:
            plot_path = f"{self.output_dir}/mnist_knn_accuracy_comparison.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"  [OK] Plot saved: {plot_path}")
        
        plt.close()
        
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        
        dim_methods = [(n, a) for n, a in zip(names, accuracies) 
                       if any(x in n for x in ['2D', '10D', '30D', '50D', '784D'])]
        
        if dim_methods:
            dim_names = [d[0] for d in dim_methods]
            dim_accs = [d[1] for d in dim_methods]
            
            x2 = np.arange(len(dim_names))
            bars2 = ax2.bar(x2, [a * 100 for a in dim_accs], width=0.5, alpha=0.8)
            
            colors = {'PCA': 'coral', 'UMAP': 'steelblue', 'Baseline': 'gray'}
            for bar, name in zip(bars2, dim_names):
                if 'PCA' in name:
                    bar.set_color(colors['PCA'])
                elif 'UMAP' in name:
                    bar.set_color(colors['UMAP'])
                else:
                    bar.set_color(colors['Baseline'])
            
            ax2.set_ylabel('Accuracy (%)', fontsize=12)
            ax2.set_xlabel('Method', fontsize=12)
            ax2.set_title(f'kNN Accuracy vs Embedding Dimension (k={self.results[0]["knn_k"]})', 
                         fontsize=14, fontweight='bold')
            ax2.set_xticks(x2)
            ax2.set_xticklabels(dim_names, rotation=45, ha='right', fontsize=10)
            ax2.set_ylim([0, 100])
            ax2.grid(True, alpha=0.3, axis='y')
            
            legend_elements = [plt.Rectangle((0,0),1,1, facecolor=colors['Baseline'], label='Baseline'),
                              plt.Rectangle((0,0),1,1, facecolor=colors['PCA'], label='PCA'),
                              plt.Rectangle((0,0),1,1, facecolor=colors['UMAP'], label='UMAP')]
            ax2.legend(handles=legend_elements, loc='lower right')
            
            plt.tight_layout()
            
            if save_plots:
                plot_path2 = f"{self.output_dir}/mnist_accuracy_vs_dimension.png"
                plt.savefig(plot_path2, dpi=150, bbox_inches='tight')
                print(f"  [OK] Plot saved: {plot_path2}")
            
            plt.close()
    
    def generate_report(self):
        """Generate test report"""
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
            else:
                return obj
        
        json_path = f"{self.output_dir}/test_results_knn.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(convert_to_native(self.results), f, indent=2, ensure_ascii=False)
        print(f"  [OK] JSON saved: {json_path}")
        
        md_path = f"{self.output_dir}/test_report_knn.md"
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write("# UMAP MNIST kNN Classification Test Report\n\n")
            f.write(f"**Test Time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Test Configuration\n")
            f.write(f"- **kNN neighbors**: k={self.results[0]['knn_k']}\n")
            f.write(f"- **Dataset**: MNIST\n")
            f.write(f"- **Train/Test split**: 80%/20%\n\n")
            
            f.write("## Results Summary\n\n")
            f.write("| Method | Dimension | Accuracy (%) | F1 Score | Time (s) |\n")
            f.write("|--------|-----------|-------------|----------|----------|\n")
            
            for result in sorted(self.results, key=lambda x: x['accuracy'], reverse=True):
                f.write(
                    f"| {result['method_name']} | "
                    f"{result['embedding_dim']}D | "
                    f"{result['accuracy_percent']:.2f} | "
                    f"{result['f1_score']:.4f} | "
                    f"{result['total_time_seconds']:.2f} |\n"
                )
            
            f.write("\n## Detailed Results\n\n")
            for result in self.results:
                f.write(f"### {result['method_name']}\n\n")
                f.write(f"- **Accuracy**: {result['accuracy_percent']:.2f}%\n")
                f.write(f"- **F1 Score**: {result['f1_score']:.4f}\n")
                f.write(f"- **Embedding Time**: {result['embed_time_seconds']:.2f}s\n")
                f.write(f"- **kNN Time**: {result['knn_time_seconds']:.2f}s\n")
                f.write(f"- **Total Time**: {result['total_time_seconds']:.2f}s\n\n")
            
            f.write("## Analysis\n\n")
            
            best = max(self.results, key=lambda x: x['accuracy'])
            baseline = next((r for r in self.results if 'Baseline' in r['method_name']), None)
            
            f.write(f"### Best Method\n")
            f.write(f"- **{best['method_name']}** with accuracy {best['accuracy_percent']:.2f}%\n\n")
            
            if baseline:
                f.write("### Comparison with Baseline\n")
                for result in self.results:
                    if result['method_name'] != baseline['method_name']:
                        diff = result['accuracy'] - baseline['accuracy']
                        sign = "+" if diff >= 0 else ""
                        f.write(f"- {result['method_name']}: {sign}{diff*100:.2f}% vs baseline\n")
        
        print(f"  [OK] Report saved: {md_path}")
        
        print("\n" + "="*60)
        print("Summary")
        print("="*60)
        
        sorted_results = sorted(self.results, key=lambda x: x['accuracy'], reverse=True)
        
        print(f"\nRanked by Accuracy (k={self.results[0]['knn_k']}):\n")
        for i, result in enumerate(sorted_results, 1):
            print(f"  {i}. {result['method_name']}: {result['accuracy_percent']:.2f}%")


def main():
    """Main function"""
    print("\n" + "="*60)
    print("UMAP MNIST kNN Classification Test")
    print("="*60)
    print("Method: kNN classifier on dimensionality-reduced space")
    print("Evaluation: Train/Test split (80%/20%)")
    print("kNN neighbors: k=100")
    print("="*60)
    
    tester = UMAPMNISTTester(output_dir="tests_our")
    
    X_train, X_test, y_train, y_test = tester.load_mnist(n_samples=10000, random_state=42)
    
    results = tester.run_comparison_tests(X_train, X_test, y_train, y_test, knn_k=100)
    
    tester.visualize_results()
    
    tester.generate_report()
    
    print("\n" + "="*60)
    print("Test Complete!")
    print("="*60)
    print(f"\nOutput files:")
    print(f"  - tests_our/test_results_knn.json")
    print(f"  - tests_our/test_report_knn.md")
    print(f"  - tests_our/mnist_knn_accuracy_comparison.png")
    print(f"  - tests_our/mnist_accuracy_vs_dimension.png")


if __name__ == "__main__":
    main()
