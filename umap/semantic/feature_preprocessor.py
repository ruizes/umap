"""
语义特征预处理模块

对提取的自监督语义特征进行预处理，优化特征分布
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import normalize
from typing import Optional


class FeaturePreprocessor:
    """
    语义特征预处理器
    
    功能：
    1. L2归一化：将特征向量归一化至单位球面
    2. 特征去噪：高斯模糊 + L1正则化
    
    参数：
        normalize: bool, 是否进行L2归一化（默认True）
        denoise: bool, 是否进行特征去噪（默认True）
        gaussian_sigma: float, 高斯模糊标准差（默认0.1）
        l1_lambda: float, L1正则化系数（默认1e-5）
    """
    
    def __init__(
        self,
        normalize: bool = True,
        denoise: bool = True,
        gaussian_sigma: float = 0.1,
        l1_lambda: float = 1e-5
    ):
        self.normalize = normalize
        self.denoise = denoise
        self.gaussian_sigma = gaussian_sigma
        self.l1_lambda = l1_lambda
        
        self.original_dim = None
        self.processed_dim = None
        
    def fit_transform(
        self,
        features: np.ndarray,
        verbose: bool = True
    ) -> np.ndarray:
        """
        拟合并转换特征
        
        参数：
            features: np.ndarray, shape (n_samples, n_features)
            verbose: bool, 是否打印处理信息
            
        返回：
            processed_features: np.ndarray, 处理后的特征
        """
        if verbose:
            print("="*60)
            print("开始特征预处理")
            print("="*60)
        
        self.original_dim = features.shape[1]
        processed = features.copy()
        
        if self.normalize:
            if verbose:
                print(f"[1/2] L2归一化...")
            processed = self._l2_normalize(processed)
            if verbose:
                print(f"  [OK] 完成，特征向量已归一化至单位球面")
        
        if self.denoise:
            if verbose:
                print(f"[2/2] 特征去噪（高斯模糊 σ={self.gaussian_sigma}, L1 λ={self.l1_lambda}）...")
            processed = self._denoise_features(processed)
            if verbose:
                print(f"  [OK] 完成，噪声已抑制")
        
        self.processed_dim = processed.shape[1]
        
        if verbose:
            print(f"\n预处理完成:")
            print(f"  原始维度: {self.original_dim}")
            print(f"  处理后维度: {self.processed_dim}")
            print(f"  特征范围: [{processed.min():.4f}, {processed.max():.4f}]")
        
        return processed
    
    def transform(self, features: np.ndarray) -> np.ndarray:
        """
        转换新特征（使用已拟合的参数）
        
        参数：
            features: np.ndarray, shape (n_samples, n_features)
            
        返回：
            processed_features: np.ndarray, 处理后的特征
        """
        processed = features.copy()
        
        if self.normalize:
            processed = self._l2_normalize(processed)
        
        if self.denoise:
            processed = self._denoise_features(processed)
        
        return processed
    
    def _l2_normalize(self, features: np.ndarray) -> np.ndarray:
        """L2归一化"""
        return normalize(features, norm='l2', axis=1)
    
    def _denoise_features(self, features: np.ndarray) -> np.ndarray:
        """特征去噪：高斯模糊 + L1正则化"""
        denoised = np.zeros_like(features)
        for i in range(features.shape[0]):
            denoised[i] = gaussian_filter1d(
                features[i], 
                sigma=self.gaussian_sigma
            )
        
        l1_penalty = self.l1_lambda * np.abs(denoised)
        denoised = denoised - l1_penalty
        denoised = np.maximum(denoised, 0)
        
        return denoised
    
    def get_params(self) -> dict:
        """获取预处理参数"""
        return {
            'normalize': self.normalize,
            'denoise': self.denoise,
            'gaussian_sigma': self.gaussian_sigma,
            'l1_lambda': self.l1_lambda,
            'original_dim': self.original_dim,
            'processed_dim': self.processed_dim
        }
    
    def __repr__(self):
        return (
            f"FeaturePreprocessor(\n"
            f"  normalize={self.normalize},\n"
            f"  denoise={self.denoise},\n"
            f"  gaussian_sigma={self.gaussian_sigma},\n"
            f"  l1_lambda={self.l1_lambda}\n"
            f")"
        )
