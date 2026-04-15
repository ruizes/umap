print("Testing UMAP environment...")
print("=" * 50)

# 测试核心包
print("\n1. Testing core packages:")
try:
    import numpy
    print(f"   OK numpy {numpy.__version__}")
except ImportError as e:
    print(f"   FAIL numpy: {e}")

try:
    import scipy
    print(f"   OK scipy {scipy.__version__}")
except ImportError as e:
    print(f"   FAIL scipy: {e}")

try:
    import sklearn
    print(f"   OK scikit-learn {sklearn.__version__}")
except ImportError as e:
    print(f"   FAIL scikit-learn: {e}")

try:
    import numba
    print(f"   OK numba {numba.__version__}")
except ImportError as e:
    print(f"   FAIL numba: {e}")

try:
    import umap
    print(f"   OK umap-learn {umap.__version__}")
except ImportError as e:
    print(f"   FAIL umap-learn: {e}")

# 测试绘图包
print("\n2. Testing plotting packages:")
try:
    import pandas
    print(f"   OK pandas {pandas.__version__}")
except ImportError as e:
    print(f"   FAIL pandas: {e}")

try:
    import matplotlib
    print(f"   OK matplotlib {matplotlib.__version__}")
except ImportError as e:
    print(f"   FAIL matplotlib: {e}")

try:
    import bokeh
    print(f"   OK bokeh {bokeh.__version__}")
except ImportError as e:
    print(f"   FAIL bokeh: {e}")

try:
    import holoviews
    print(f"   OK holoviews {holoviews.__version__}")
except ImportError as e:
    print(f"   FAIL holoviews: {e}")

try:
    import datashader
    print(f"   OK datashader {datashader.__version__}")
except ImportError as e:
    print(f"   FAIL datashader: {e}")

try:
    import skimage
    print(f"   OK scikit-image {skimage.__version__}")
except ImportError as e:
    print(f"   FAIL scikit-image: {e}")

try:
    import colorcet
    print(f"   OK colorcet {colorcet.__version__}")
except ImportError as e:
    print(f"   FAIL colorcet: {e}")

# 测试umap.plot
print("\n3. Testing umap.plot:")
try:
    import umap.plot
    print("   OK umap.plot imported successfully!")
except ImportError as e:
    print(f"   FAIL umap.plot: {e}")

print("\n" + "=" * 50)
print("Environment verification completed!")
