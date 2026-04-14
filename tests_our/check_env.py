"""
简单的环境测试脚本
"""

import sys
import io

# 设置UTF-8编码输出
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("Python版本:", sys.version)

try:
    import numpy as np
    print("[OK] NumPy版本:", np.__version__)
except ImportError:
    print("[ERROR] NumPy未安装")

try:
    import sklearn
    print("[OK] Scikit-learn版本:", sklearn.__version__)
except ImportError:
    print("[ERROR] Scikit-learn未安装")

try:
    import umap
    print("[OK] UMAP版本:", umap.__version__)
except ImportError:
    print("[ERROR] UMAP未安装")

try:
    import matplotlib
    print("[OK] Matplotlib版本:", matplotlib.__version__)
except ImportError:
    print("[ERROR] Matplotlib未安装")

print("\n环境检查完成！")
