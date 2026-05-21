#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import sys
import os
log_path = "/scratch/p25cs0003/New_Paper/fc_score_hp_score.log"
# Ensure directory exists (optional but safe)
os.makedirs(os.path.dirname(log_path), exist_ok=True)
# Redirect all standard output and errors to file
sys.stdout = open(log_path, "w", buffering=1)  # line-buffered
sys.stderr = sys.stdout

print("Logging started...\n")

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


# Dictionary for easy access
# THRESHOLDS = {
#     "vit_base_patch16_224" : {
#         80: {'jsd': 0.0055196573957800865, 'hp': 4.051114535432499},
#         85: {'jsd': 0.006479961331933737, 'hp': 4.1402961726446526},
#         90: {'jsd': 0.007770183961838484, 'hp': 4.244476721243556},
#         95: {'jsd': 0.009761852212250233, 'hp': 4.383108592015678},
#     },
#     "resnet18" : {
#         80: {'jsd': 0.009981006383895874, 'hp': 4.051114535432499},
#         85: {'jsd': 0.010924197733402252, 'hp': 4.1402961726446526},
#         90: {'jsd': 0.012286776676774025, 'hp': 4.244476721243556},
#         95: {'jsd': 0.01478397473692894, 'hp': 4.383108592015678},
#     },
#     "deit_small_patch16_224" : {
#         80: {'jsd': 0.004710064269602299, 'hp':  4.051114535432499},
#         85: {'jsd': 0.005184884648770094, 'hp': 4.1402961726446526},
#         90: {'jsd': 0.005816021468490362, 'hp': 4.244476721243556},
#         95: {'jsd': 0.0068000368773937225, 'hp':  4.383108592015678},
#     },
#     "resnet152" : {
#         80: {'jsd': 0.0016295160166919231, 'hp': 4.051114535432499},
#         85: {'jsd': 0.0020235299598425627, 'hp': 4.1402961726446526},
#         90: {'jsd': 0.0025722975842654705, 'hp': 4.244476721243556},
#         95: {'jsd': 0.0034394096583127975, 'hp': 4.383108592015678},
#     },
#      "vit_small_patch16_224" : {
#         80: {'jsd':  0.013694413006305695, 'hp':  4.051114535432499},
#         85: {'jsd': 0.015095739625394344, 'hp': 4.1402961726446526},
#         90: {'jsd': 0.017025688663125038, 'hp': 4.244476721243556},
#         95: {'jsd': 0.020188547670841217, 'hp':  4.383108592015678},
#     },
#     "deit_base_patch16_224" : {
#         80: {'jsd': 0.005759733729064465, 'hp': 4.051114535432499},
#         85: {'jsd':  0.006332218647003174, 'hp': 4.1402961726446526},
#         90: {'jsd': 0.007118654437363148, 'hp': 4.244476721243556},
#         95: {'jsd': 0.008363787084817886, 'hp': 4.383108592015678},
#     },
# }

# Dictionary for easy access
THRESHOLDS = {
    "vit_base_patch16_224" : {
        80: {'fc': 0.43268656730651855, 'hp': 4.051114535432499},
        85: {'fc': 0.4619878828525543, 'hp': 4.140296172644652},
        90: {'fc': 0.49812114238739014, 'hp': 4.244476721243556},
        95: {'fc': 0.551698625087738, 'hp': 4.383108592015678},
    },
    "resnet18" : {
        80: {'fc': 0.5854295492172241, 'hp': 4.051114535432499},
        85: {'fc': 0.6065564751625061, 'hp': 4.140296172644652},
        90: {'fc': 0.6342377662658691, 'hp': 4.244476721243556},
        95: {'fc': 0.6776675581932068, 'hp': 4.383108592015678},
    },
    'deit_base_patch16_224' : {
        80: {'fc': 0.6078925728797913, 'hp': 4.051114535432499},
        85: {'fc': 0.6426592469215393, 'hp': 4.140296172644652},
        90: {'fc': 0.6894092559814453, 'hp': 4.244476721243556},
        95: {'fc': 0.7605705261230469, 'hp': 4.383108592015678},
    },
    'vit_small_patch16_224' : {
        80: {'fc': 0.5782654285430908, 'hp': 4.051114535432499},
        85: {'fc': 0.5960770845413208, 'hp': 4.140296172644652},
        90: {'fc': 0.6189752817153931, 'hp': 4.244476721243556},
        95: {'fc': 0.654041588306427, 'hp': 4.383108592015678},
    },
    'deit_small_patch16_224' : {
        80: {'fc': 0.6400430202484131, 'hp': 4.051114535432499},
        85: {'fc':  0.6738703846931458, 'hp': 4.140296172644652},
        90: {'fc': 0.7163899540901184, 'hp': 4.244476721243556},
        95: {'fc': 0.7781354784965515, 'hp': 4.383108592015678},
    },
    'resnet152' : {
        80: {'fc': 0.8134165406227112, 'hp': 4.051114535432499},
        85: {'fc':  0.8534697890281677, 'hp': 4.140296172644652},
        90: {'fc': 0.9027240872383118, 'hp': 4.244476721243556},
        95: {'fc': 0.9726670384407043, 'hp': 4.383108592015678},
    }
}

# Paths and Configuration
PATH_TO_DATASET_VAL = '/scratch/p25cs0003/imagnet_dataset/val/imagenet_validation'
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

# Detector Functions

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

# Data Loading and Model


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
    

base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

ds_val = ImageFolder(PATH_TO_DATASET_VAL, transform=base_transform)
loader_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(device.type=='cuda'))

print(f'Validation dataset size: {len(ds_val)}')

# Pipeline Implementations
def base_pipeline(model, x: torch.Tensor) -> torch.Tensor:
    """
    Base Pipeline:
    1. Apply preprocess_batch_butterworth_webp(40, 2, 70)
    2. Apply normalization and pass to model
    Returns: logits
    """
    x_processed = preprocess_batch_butterworth_webp(x, cutoff=40, order=2, quality=70)
    with torch.no_grad():
        logits = model(x_processed)
    return logits


def improved_pipeline(model, x: torch.Tensor, thresholds_fc: list, thresholds_hp: list, model_name: str):
    """
    Improved Pipeline (optimized for multiple thresholds):
    1. Get image A (input), apply preprocessing to get B
    2. Pass both through model (with normalization), compute JSD ONCE
    3. Compute High Pass entropy on A ONCE
    4. For each threshold pair, compute decisions
    
    Args:
        model: The neural network model
        x: Input batch
        thresholds_fc: List of FC thresholds
        thresholds_hp: List of High Pass entropy thresholds
    Returns: dict with results for each threshold pair
        Key: (fc_thresh, hp_thresh) tuple
        Value: {'logits': logits, 'fc_detected': bool tensor, 'hp_detected': bool tensor}
    """
    batch_size = x.size(0)

    fe = FeatureExtractor(model_name, model, device)
    fc_detector = FeatureConsistencyDetector(fe, multi_layer=True)
        
    with torch.no_grad():
        x_rect = preprocess_batch_butterworth_webp(x, cutoff=40, order=2, quality=70)
        # Get logits for A and B (with normalization) - COMPUTED ONCE
        logits_A = model(x)
        logits_B = model(x_rect)
        
        fc_scores = fc_detector.compute(x, x_rect)
        hp_scores = torch.tensor([highpass_entropy(tensor_to_numpy(x[i])) for i in range(batch_size)], device=x.device)
    
    # Decision for each threshold pair - vectorized comparison
    results = {}
    for fc_thresh, hp_thresh in zip(thresholds_fc, thresholds_hp):
        fc_detected = fc_scores > fc_thresh
        hp_detected = hp_scores > hp_thresh
        
        use_B = fc_detected | hp_detected
        logits_output = torch.where(
            use_B.unsqueeze(1).expand_as(logits_A),
            logits_B,
            logits_A
        )
        
        results[(fc_thresh, hp_thresh)] = {
            'logits': logits_output,
            'fc_detected': fc_detected,
            'hp_detected': hp_detected
        }
    
    return results


# Evaluation Functions

def evaluate_pipelines(model, attack, thresholds_fc: list, thresholds_hp: list, model_name: str):
    """
    Evaluate both pipelines against a specific attack for all thresholds at once.
    
    Args:
        model: The neural network model
        attack: The attack method (or None for no attack)
        thresholds_fc: List of FC thresholds
        threshold_hp: List of High Pass entropy thresholds
        model_name: Name of the model
    
    Returns: dict with results for each threshold
        Key: (fc_thresh, hp_thresh) tuple
        Value: {'base_acc': float, 'improved_acc': float, 'fc_rate': float, 'total_detection_rate': float}
    """
    # Initialize results dict
    results = {(fc_t, hp_t): {'base_correct': 0, 'improved_correct': 0, 'fc_det': 0, 'total_det': 0, 'hp_det': 0} 
               for fc_t, hp_t in zip(thresholds_fc, thresholds_hp)}
    total = 0
    
    for x, y in tqdm(loader_val, leave=False):
        x, y = x.to(device), y.to(device)
        
        # Generate adversarial examples
        if attack is not None:
            x_adv = attack(x, y)
        else:
            x_adv = x
        
        # Base Pipeline
        logits_base = base_pipeline(model, x_adv)
        preds_base = logits_base.argmax(dim=1)
        base_correct = (preds_base == y).sum().item()
        
        # Improved Pipeline - compute all thresholds at once
        pipeline_results = improved_pipeline(model, x_adv, thresholds_fc, thresholds_hp, model_name)
        
        # Aggregate results for each threshold
        for (fc_t, hp_t), pipeline_result in pipeline_results.items():
            logits_improved = pipeline_result['logits']
            fc_det = pipeline_result['fc_detected']
            hp_det = pipeline_result['hp_detected']
            
            preds_improved = logits_improved.argmax(dim=1)
            improved_correct = (preds_improved == y).sum().item()
            
            results[(fc_t, hp_t)]['base_correct'] += base_correct
            results[(fc_t, hp_t)]['improved_correct'] += improved_correct
            results[(fc_t, hp_t)]['fc_det'] += fc_det.sum().item()
            results[(fc_t, hp_t)]['total_det'] += (fc_det | hp_det).sum().item()  # Total detection if either detector flags
            results[(fc_t, hp_t)]['hp_det'] += hp_det.sum().item()
        
        total += y.size(0)
    
    # Compute rates
    final_results = {}
    for (fc_t, hp_t), result in results.items():
        final_results[(fc_t, hp_t)] = {
            'base_acc': result['base_correct'] / total,
            'improved_acc': result['improved_correct'] / total,
            'fc_rate': result['fc_det'] / total,
            'total_detection_rate': result['total_det'] / total,
            'hp_rate': result['hp_det'] / total
        }
    
    return final_results


from torchattacks import FGSM, BIM, PGD, APGD, AutoAttack

QUANTILES = [80, 85, 90, 95]

for model_name in THRESHOLDS.keys():
    print(f"\nEvaluating model: {model_name}")
    model = timm.create_model(model_name, pretrained=True).to(device).eval()
    
    thresholds_fc = [THRESHOLDS[model_name][q]['fc'] for q in QUANTILES]
    thresholds_hp = [THRESHOLDS[model_name][q]['hp'] for q in QUANTILES]
    
    # Evaluate on clean data
    print("Evaluating on clean data...")
    results_clean = evaluate_pipelines(model, attack=None, thresholds_fc=thresholds_fc, thresholds_hp=thresholds_hp, model_name=model_name)
    print(f"Clean results: {results_clean}")
    
    # Evaluate on adversarial attacks
    for attack_cls in [FGSM, BIM,]:
        for eps in (0.05, 0.1, 0.15, 0.2):
            print(f"Evaluating attack: {attack_cls.__name__} with eps={eps}")
            attack = attack_cls(model, eps=eps)
            results_attack = evaluate_pipelines(model, attack=attack, thresholds_fc=thresholds_fc, thresholds_hp=thresholds_hp, model_name=model_name)
            print(f"Attack results: {results_attack}")
    for attack_cls in [PGD,]:
        for eps in (0.05, 0.1, 0.15,):
            print(f"Evaluating attack: {attack_cls.__name__} with eps={eps}")
            attack = attack_cls(model, eps=eps, steps=50, alpha = min(2/255, eps/50))
            results_attack = evaluate_pipelines(model, attack=attack, thresholds_fc=thresholds_fc, thresholds_hp=thresholds_hp, model_name=model_name)
            print(f"Attack results: {results_attack}")
    for attack_cls in [APGD,]:
        for eps in (0.05, 0.1, 0.15,):
            print(f"Evaluating attack: {attack_cls.__name__} with eps={eps}")
            attack = attack_cls(model, eps=eps, steps=50)
            results_attack = evaluate_pipelines(model, attack=attack, thresholds_fc=thresholds_fc, thresholds_hp=thresholds_hp, model_name=model_name)
            print(f"Attack results: {results_attack}")
    for attack_cls in [AutoAttack,]:
        for eps in (0.05, 0.1, 0.15, ):
            print(f"Evaluating attack: {attack_cls.__name__} with eps={eps}")
            attack = attack_cls(model, eps=eps)
            results_attack = evaluate_pipelines(model, attack=attack, thresholds_fc=thresholds_fc, thresholds_hp=thresholds_hp, model_name=model_name)
            print(f"Attack results: {results_attack}")
    



