# Imports and Config
import os
import io
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder

import timm
from PIL import Image
from torchattacks import FGSM, BIM, PGD, APGD, AutoAttack
from scipy.stats import kurtosis, skew, entropy as scipy_entropy
from scipy import ndimage
from tqdm import tqdm

# Reproducibility
np.random.seed(42)
random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

# Paths and Configuration
PATH_TO_DATASET_TRAIN = '/home/palashdas/Aniket/ToBeDone_updated_v2/imagenet-mini/train'
# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
# Global params
TEMP_T = 5.0
BATCH_SIZE = 64
NUM_WORKERS = 4
QUANTILES = [80, 85, 90, 95]

# Utility Functions

def normalize_tensor(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std

def tensor_to_numpy(x: torch.Tensor) -> np.ndarray:
    """Convert tensor (CHW or NCHW) to numpy HWC in [0,1]."""
    if x.dim() == 4:
        x = x.squeeze(0)
    return x.detach().cpu().numpy().transpose(1, 2, 0).clip(0, 1)

# Butterworth + WebP Preprocessing

def webp_compression(img, quality: int = 70):
    if isinstance(img, torch.Tensor):
        img = transforms.ToPILImage()(img.cpu().squeeze().clamp(0, 1))
    elif not isinstance(img, Image.Image):
        raise TypeError('Input should be a PIL Image or a torch.Tensor')
    buffer = io.BytesIO()
    img.save(buffer, format='WEBP', quality=quality)
    buffer.seek(0)
    webp_image = Image.open(buffer)
    return webp_image

def butterworth_low_pass_filter(img, cutoff: float = 40, order: int = 2):
    if isinstance(img, torch.Tensor):
        if img.dim() == 4:
            img = img.squeeze(0)
        img_np = img.detach().cpu().numpy().transpose(1, 2, 0)
        img_np = np.clip(img_np, 0.0, 1.0).astype(float)
    elif isinstance(img, Image.Image):
        img_np = np.array(img).astype(float) / 255.0
    else:
        raise TypeError('Input should be a PIL Image or torch.Tensor')

    filtered_img = np.zeros_like(img_np)
    rows, cols = img_np.shape[0], img_np.shape[1]
    crow, ccol = rows // 2, cols // 2
    y, x = np.mgrid[-crow:rows-crow, -ccol:cols-ccol]
    d = np.sqrt(x**2 + y**2)
    mask = 1 / (1 + (d / float(cutoff))**(2 * int(order)))

    for c in range(img_np.shape[2]):
        channel = img_np[:, :, c]
        f_transform = np.fft.fft2(channel)
        f_shift = np.fft.fftshift(f_transform)
        f_filtered = f_shift * mask
        f_inv = np.fft.ifftshift(f_filtered)
        img_filtered = np.real(np.fft.ifft2(f_inv))
        filtered_img[:, :, c] = img_filtered

    filtered_img = np.clip(filtered_img, 0, 1)
    filtered_uint8 = (filtered_img * 255).astype(np.uint8)
    return Image.fromarray(filtered_uint8)

_to_tensor = transforms.ToTensor()

def preprocess_batch_butterworth_webp(x: torch.Tensor, cutoff: float = 40, order: int = 2, quality: int = 70) -> torch.Tensor:
    """Apply Butterworth filter followed by WebP compression."""
    out = []
    for i in range(x.size(0)):
        pil = transforms.ToPILImage()(x[i].detach().cpu().clamp(0, 1))
        pil = butterworth_low_pass_filter(pil, cutoff=cutoff, order=order)
        pil = webp_compression(pil, quality=quality)
        out.append(_to_tensor(pil))
    return normalize_tensor(torch.stack(out, dim=0).to(x.device))

# JSD Detector
def softmax_temperature_torch(logits: torch.Tensor, T: float = 5.0) -> torch.Tensor:
    assert T > 0, 'Temperature must be positive'
    return torch.softmax(logits / T, dim=-1)

def kl_divergence_torch(P: torch.Tensor, Q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    P = torch.clamp(P, eps, 1.0)
    Q = torch.clamp(Q, eps, 1.0)
    return torch.sum(P * (torch.log(P) - torch.log(Q)), dim=-1)

def js_divergence_torch(P: torch.Tensor, Q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    M = 0.5 * (P + Q)
    return 0.5 * kl_divergence_torch(P, M, eps) + 0.5 * kl_divergence_torch(Q, M, eps)

# High Pass Detector
def histogram_entropy(img: np.ndarray, bins: int = 256) -> float:
    gray = np.mean(img, axis=2) if img.ndim == 3 else img
    hist, _ = np.histogram(gray.flatten(), bins=bins, range=(0, 1), density=True)
    hist = hist + 1e-12
    hist = hist / hist.sum()
    return float(scipy_entropy(hist))

def _highpass_filter(img: np.ndarray) -> np.ndarray:
    gray = np.mean(img, axis=2) if img.ndim == 3 else img
    laplacian = ndimage.laplace(gray)
    return laplacian

def highpass_entropy(img: np.ndarray, bins: int = 256) -> float:
    hp = _highpass_filter(img)
    hp_norm = (hp - hp.min()) / (hp.max() - hp.min() + 1e-12)
    return histogram_entropy(hp_norm, bins)


def normalize_features(h: torch.Tensor) -> torch.Tensor:
    """Normalize features along last dimension. Critical for JSD on features!"""
    return h / (h.norm(dim=-1, keepdim=True) + 1e-12)

# Model registry and feature extraction
class FeatureExtractor:
    """Extracts intermediate features from various model architectures"""
    
    def __init__(self, model_name: str, model, device):
        self.model_name = model_name
        self.model = model
        self.device = device
        self.is_vit = 'vit_' in model_name or 'deit_' in model_name
        self.is_resnet = 'resnet' in model_name
        self.features = {}
        self._register_hooks()
    
    def _register_hooks(self):
        if self.is_vit:
            # For ViT: hook into the last transformer block
            self.model.blocks[-1].register_forward_hook(self._hook_vit_last_block)
            self.model.blocks[-2].register_forward_hook(self._hook_vit_second_last_block)
            self.model.blocks[-3].register_forward_hook(self._hook_vit_third_last_block)
        elif self.is_resnet:
            # For ResNet: hook into layer4 (last residual block)
            self.model.layer4[-1].register_forward_hook(self._hook_resnet_layer4)
            self.model.layer3[-1].register_forward_hook(self._hook_resnet_layer3)
    
    def _hook_vit_last_block(self, module, input, output):
        self.features['vit_last_block'] = output  # [B, N, D]
    
    def _hook_vit_second_last_block(self, module, input, output):
        self.features['vit_second_last_block'] = output
    
    def _hook_vit_third_last_block(self, module, input, output):
        self.features['vit_third_last_block'] = output
    
    def _hook_resnet_layer4(self, module, input, output):
        self.features['resnet_layer4'] = output  # [B, 512, H, W]
    
    def _hook_resnet_layer3(self, module, input, output):
        self.features['resnet_layer3'] = output
    
    def extract_cls_token(self, x):
        """Extract CLS token for ViT models"""
        if self.is_vit and 'vit_last_block' in self.features:
            # CLS token is the first token
            return self.features['vit_last_block'][:, 0, :]  # [B, D]
        return None
    
    def extract_all_tokens(self, x):
        """Extract all tokens for ViT models"""
        if self.is_vit and 'vit_last_block' in self.features:
            return self.features['vit_last_block']  # [B, N, D]
        return None
    
    def extract_spatial_features(self, x):
        """Extract spatially averaged features for ResNet"""
        if self.is_resnet and 'resnet_layer4' in self.features:
            return torch.mean(self.features['resnet_layer4'], dim=[2, 3])  # [B, C]
        return None
    
    def clear(self):
        self.features = {}

print("FeatureExtractor class defined")

# class JSDFeatureDistributionDetector:
#     """JSD over feature distributions: JSD(p(x), p(rectified(x)))"""
    
#     def __init__(self, feature_extractor: FeatureExtractor, temperature: float = 5.0):
#         """
#         Args:
#             feature_extractor: FeatureExtractor instance with registered hooks
#             temperature: Temperature for softmax (higher = softer dist)
#         """
#         self.feature_extractor = feature_extractor
#         self.temperature = temperature
    
#     def compute(self, x: torch.Tensor, x_rectified: torch.Tensor) -> torch.Tensor:
#         """
#         Compute JSD between feature distributions of x and rectified(x).
#         CRITICAL: Features are L2-normalized before converting to distributions.
        
#         Args:
#             x: Original image [B, C, H, W]
#             x_rectified: Rectified image [B, C, H, W]
#         Returns:
#             [B] JSD distances
#         """
#         is_vit = self.feature_extractor.is_vit
#         is_resnet = self.feature_extractor.is_resnet
        
#         if is_vit:
#             # Extract CLS token and convert to distribution
#             self.feature_extractor.clear()
#             _ = self.feature_extractor.model(x)
#             h_x = self.feature_extractor.extract_cls_token(x)  # [B, D]
            
#             self.feature_extractor.clear()
#             _ = self.feature_extractor.model(x_rectified)
#             h_rect = self.feature_extractor.extract_cls_token(x_rectified)  # [B, D]
            
#             if h_x is None or h_rect is None:
#                 return torch.zeros(x.shape[0], device=x.device)
            
#             # CRITICAL: Normalize features first!
#             h_x_norm = normalize_features(h_x)  # [B, D]
#             h_rect_norm = normalize_features(h_rect)  # [B, D]
            
#             # Convert to distributions via softmax with temperature
#             p_x = softmax_temperature_torch(h_x_norm, T=self.temperature)  # [B, D]
#             p_rect = softmax_temperature_torch(h_rect_norm, T=self.temperature)  # [B, D]
            
#             # Compute JSD
#             jsd = js_divergence_torch(p_x, p_rect)  # [B]
#             return jsd
        
#         elif is_resnet:
#             # Extract spatial features and flatten
#             self.feature_extractor.clear()
#             _ = self.feature_extractor.model(x)
#             feat_x = self.feature_extractor.features.get('resnet_layer4', None)  # [B, C, H, W]
            
#             self.feature_extractor.clear()
#             _ = self.feature_extractor.model(x_rectified)
#             feat_rect = self.feature_extractor.features.get('resnet_layer4', None)
            
#             if feat_x is None or feat_rect is None:
#                 return torch.zeros(x.shape[0], device=x.device)
            
#             # Flatten spatial dimensions: [B, C, H, W] -> [B, C]
#             h_x = torch.mean(feat_x, dim=[2, 3])  # [B, C]
#             h_rect = torch.mean(feat_rect, dim=[2, 3])  # [B, C]
            
#             # CRITICAL: Normalize features
#             h_x_norm = normalize_features(h_x)  # [B, C]
#             h_rect_norm = normalize_features(h_rect)  # [B, C]
            
#             # Convert to distributions
#             p_x = softmax_temperature_torch(h_x_norm, T=self.temperature)  # [B, C]
#             p_rect = softmax_temperature_torch(h_rect_norm, T=self.temperature)  # [B, C]
            
#             # Compute JSD
#             jsd = js_divergence_torch(p_x, p_rect)  # [B]
#             return jsd
        
#         return torch.zeros(x.shape[0], device=x.device)


class FeatureConsistencyDetector:
    """Feature Consistency: D(x) = ||h_l(x) - h_l(rectified(x))||/||h_l(x)|| (NORMALIZED)"""

    def __init__(self, feature_extractor: FeatureExtractor, multi_layer: bool = True, normalize: bool = True):
        self.feature_extractor = feature_extractor
        self.multi_layer = multi_layer
        self.normalize = normalize  # Normalize by original feature magnitude

    def compute(self, x: torch.Tensor, x_rectified: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Original image [B, C, H, W]
            x_rectified: Rectified (Butterworth+WebP) image [B, C, H, W]
        Returns:
            [B] feature consistency distances (normalized)
        """
        is_vit = self.feature_extractor.is_vit
        is_resnet = self.feature_extractor.is_resnet

        distances = []

        if is_vit:
            # Extract CLS tokens from last blocks
            self.feature_extractor.clear()
            _ = self.feature_extractor.model(x)
            h_x_last = self.feature_extractor.extract_cls_token(x)
            h_x_second = self.feature_extractor.features.get('vit_second_last_block', None)
            h_x_third = self.feature_extractor.features.get('vit_third_last_block', None)

            self.feature_extractor.clear()
            _ = self.feature_extractor.model(x_rectified)
            h_rect_last = self.feature_extractor.extract_cls_token(x_rectified)
            h_rect_second = self.feature_extractor.features.get('vit_second_last_block', None)
            h_rect_third = self.feature_extractor.features.get('vit_third_last_block', None)

            if self.multi_layer and h_x_second is not None and h_rect_second is not None:
                h_x_second_cls = h_x_second[:, 0, :]
                h_rect_second_cls = h_rect_second[:, 0, :]
                if self.normalize:
                    h_x_second_norm = normalize_features(h_x_second_cls)
                    h_rect_second_norm = normalize_features(h_rect_second_cls)
                    dist_second = torch.norm(h_x_second_norm - h_rect_second_norm, dim=-1)
                else:
                    dist_second = torch.norm(h_x_second_cls - h_rect_second_cls, dim=-1)
                
                h_x_third_cls = h_x_third[:, 0, :]
                h_rect_third_cls = h_rect_third[:, 0, :]
                if self.normalize:
                    h_x_third_norm = normalize_features(h_x_third_cls)
                    h_rect_third_norm = normalize_features(h_rect_third_cls)
                    dist_third = torch.norm(h_x_third_norm - h_rect_third_norm, dim=-1)
                else:
                    dist_third = torch.norm(h_x_third_cls - h_rect_third_cls, dim=-1)
                
                if self.normalize:
                    h_x_last_norm = normalize_features(h_x_last)
                    h_rect_last_norm = normalize_features(h_rect_last)
                    dist_last = torch.norm(h_x_last_norm - h_rect_last_norm, dim=-1)
                else:
                    dist_last = torch.norm(h_x_last - h_rect_last, dim=-1)
                
                # Multi-layer aggregation: weighted combination
                distances = 0.5 * dist_last + 0.3 * dist_second + 0.2 * dist_third
            else:
                if self.normalize:
                    h_x_last_norm = normalize_features(h_x_last)
                    h_rect_last_norm = normalize_features(h_rect_last)
                    distances = torch.norm(h_x_last_norm - h_rect_last_norm, dim=-1)
                else:
                    distances = torch.norm(h_x_last - h_rect_last, dim=-1)
        
        elif is_resnet:
            # Extract spatial features from layer4
            self.feature_extractor.clear()
            _ = self.feature_extractor.model(x)
            h_x = self.feature_extractor.extract_spatial_features(x)
            
            self.feature_extractor.clear()
            _ = self.feature_extractor.model(x_rectified)
            h_rect = self.feature_extractor.extract_spatial_features(x_rectified)
            
            if h_x is not None and h_rect is not None:
                if self.normalize:
                    h_x_norm = normalize_features(h_x)
                    h_rect_norm = normalize_features(h_rect)
                    distances = torch.norm(h_x_norm - h_rect_norm, dim=-1)
                else:
                    distances = torch.norm(h_x - h_rect, dim=-1)
        
        return distances if isinstance(distances, torch.Tensor) else torch.tensor(distances, device=x.device)
    

# Data loading and model init (DeiT Base)
base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # keep in [0,1]; we will normalize in code
])

ds_test = ImageFolder(PATH_TO_DATASET_TRAIN, transform=base_transform)

MAX_SAMPLES = None
if MAX_SAMPLES is not None:
    # Subsample deterministically for speed
    idx = list(range(min(MAX_SAMPLES, len(ds_test))))
    from torch.utils.data import Subset
    ds_eval = Subset(ds_test, idx)
else:
    ds_eval = ds_test

train_loader = DataLoader(ds_eval, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(device.type=='cuda'))

print(len(train_loader))



for model_name in ['resnet18', 'vit_base_patch16_224', 'deit_base_patch16_224', 
                   'vit_small_patch16_224', 'deit_small_patch16_224', 'resnet152']:
    fc_clean_list = []
    high_pass_clean_list = []
    processed = 0

    model = timm.create_model(model_name, pretrained=True).to(device).eval()

    for batch in train_loader:
        x, y = batch
        x = x.to(device)
        
        fe = FeatureExtractor(model_name, model, device)
        fc_detector = FeatureConsistencyDetector(fe, multi_layer=True)
        
        # Clean
        with torch.no_grad():
            
            x_rect = preprocess_batch_butterworth_webp(x, cutoff=40, order=2, quality=70)
            fc_scores = fc_detector.compute(x, x_rect)  # Feature Consistency detector
            fc_clean_list.append(fc_scores)
        for i in range(x.size(0)):
            # Clean - convert single image from CHW to HWC
            img_clean = tensor_to_numpy(x[i])
            high_pass_value = highpass_entropy(img_clean)
            high_pass_clean_list.append(high_pass_value)
            
        processed += x.size(0)
        
        if (processed % (BATCH_SIZE*500)) == 0:
            print(f'Processed {processed} samples...')
    fc_clean = torch.cat(fc_clean_list).detach().cpu().numpy()
    high_pass_clean = np.array(high_pass_clean_list)
    # high_pass_clean = np.array(high_pass_clean_list)
    print(f'Finished processing {model_name}. Computing thresholds...')
    for quant in (0.8, 0.85, 0.9, 0.95):
        threshold_hp = float(np.quantile(high_pass_clean, quant))
        threshold_fc = float(np.quantile(fc_clean, quant))
        print(f'Threshold for High Pass {quant}, {threshold_hp}')
        print(f'Threshold for FC {quant}, {threshold_fc}')
