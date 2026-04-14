"""
自监督预训练特征提取器

支持DINO-v2模型，提取图像的高层语义特征
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import numpy as np
from typing import Optional, Union, List, Tuple
import warnings

try:
    import torch
    import torch.nn as nn
    from torchvision import transforms
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. Feature extraction will be disabled.")

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class FeatureExtractor:
    """
    自监督预训练特征提取器
    
    支持的模型：
    - DINO-v2-Base: 语义特征更贴合图像分类与聚类任务
    
    参数：
        model_name: str, 模型名称 ('dino-v2-base')
        device: str, 计算设备 ('cuda', 'cpu' 或 'auto')
        freeze: bool, 是否冻结模型参数（默认True）
    """
    
    def __init__(
        self,
        model_name: str = 'dino-v2-base',
        device: str = 'auto',
        freeze: bool = True
    ):
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for feature extraction. "
                "Install it with: pip install torch torchvision"
            )
        
        self.model_name = model_name.lower()
        self.freeze = freeze
        self.device = self._get_device(device)
        self.model = None
        self.transform = None
        self.feature_dim = 768
        
        self._load_model()
        
    def _get_device(self, device: str) -> str:
        """确定计算设备"""
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device
    
    def _load_model(self):
        """加载预训练模型"""
        print(f"加载预训练模型: {self.model_name}")
        
        if self.model_name in ['dino-v2-base', 'dino-v2', 'dinov2']:
            self._load_dino_v2()
        else:
            raise ValueError(
                f"不支持的模型: {self.model_name}. "
                f"支持的模型: 'dino-v2-base'"
            )
        
        if self.freeze:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()
        
        print(f"[OK] 模型加载完成，特征维度: {self.feature_dim}")
    
    def _load_dino_v2(self):
        """加载DINO-v2模型"""
        model_name = 'dinov2_vitb14'
        print(f"  从PyTorch Hub加载: {model_name}")
        
        self.model = torch.hub.load(
            'facebookresearch/dinov2',
            model_name,
            pretrained=True
        )
        self.model = self.model.to(self.device)
        
        self.transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.feature_dim = 768
        print("  使用DINO-v2-ViT-B/14模型")
    
    def extract_features(
        self,
        images: Union[List, np.ndarray],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        批量提取图像特征
        
        参数：
            images: 图像列表或数组
                - List: PIL Image列表或图像路径列表
                - np.ndarray: (N, H, W, C) 或 (N, C, H, W)
            batch_size: int, 批处理大小
            show_progress: bool, 是否显示进度
            
        返回：
            features: np.ndarray, shape (N, 768)
        """
        if not isinstance(images, (list, np.ndarray)):
            raise TypeError(f"images必须是list或np.ndarray，当前类型: {type(images)}")
        
        # 转换为PIL Image列表
        if isinstance(images, np.ndarray):
            images = self._numpy_to_pil(images)
        
        # 提取特征
        features_list = []
        n_samples = len(images)
        
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(
                range(0, n_samples, batch_size),
                desc="提取特征"
            )
        else:
            iterator = range(0, n_samples, batch_size)
        
        with torch.no_grad():
            for i in iterator:
                batch_images = images[i:i+batch_size]
                batch_features = self._extract_batch(batch_images)
                features_list.append(batch_features)
        
        features = np.vstack(features_list)
        return features
    
    def _numpy_to_pil(self, images: np.ndarray) -> List:
        """将numpy数组转换为PIL Image列表"""
        # 假设输入是 (N, H, W, C) 格式
        if images.ndim == 4:
            if images.shape[3] == 3:  # (N, H, W, C)
                pass
            elif images.shape[1] == 3:  # (N, C, H, W)
                images = np.transpose(images, (0, 2, 3, 1))
        
        # 转换为PIL Image
        pil_images = []
        for img in images:
            # 确保像素值在0-255范围
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)
            pil_images.append(Image.fromarray(img))
        
        return pil_images
    
    def _extract_batch(self, batch_images: List) -> np.ndarray:
        """提取一个批次的特征"""
        processed_images = []
        for img in batch_images:
            if isinstance(img, str):
                img = Image.open(img).convert('RGB')
            elif not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            processed_images.append(img)
        
        batch_tensors = []
        for img in processed_images:
            tensor = self.transform(img)
            batch_tensors.append(tensor)
        
        batch = torch.stack(batch_tensors).to(self.device)
        
        with torch.no_grad():
            output = self.model(batch)
            if isinstance(output, torch.Tensor):
                features = output
            else:
                features = output[0]
            
            if features.dim() == 3:
                features = features[:, 0]
        
        features = features.cpu().numpy()
        
        return features
    
    def __repr__(self):
        return (
            f"FeatureExtractor(\n"
            f"  model_name='{self.model_name}',\n"
            f"  device='{self.device}',\n"
            f"  freeze={self.freeze},\n"
            f"  feature_dim={self.feature_dim}\n"
            f")"
        )


def check_torch_availability():
    """检查PyTorch是否可用"""
    if not TORCH_AVAILABLE:
        raise ImportError(
            "特征提取功能需要PyTorch支持。\n"
            "请安装: pip install torch torchvision\n"
            "或使用conda: conda install pytorch torchvision -c pytorch"
        )
    return True
