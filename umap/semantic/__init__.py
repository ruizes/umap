"""
UMAP改进版：基于自监督语义特征的多尺度k-NN图构建

核心创新：使用DINO-v2自监督预训练模型提取图像语义特征，
替换原始像素输入，构建更准确的多尺度k-NN图。

作者：UMAP改进团队
日期：2026-04-11
"""

from .semantic_umap import SemanticUMAP
from .feature_extractor import FeatureExtractor
from .feature_preprocessor import FeaturePreprocessor
from .multiscale_knn import MultiScaleKNNBuilder

__version__ = '0.1.0'
__all__ = [
    'SemanticUMAP',
    'FeatureExtractor', 
    'FeaturePreprocessor',
    'MultiScaleKNNBuilder'
]
