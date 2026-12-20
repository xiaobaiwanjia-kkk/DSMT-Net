"""
DDGAN 1D Spectral Generator for Hyperspectral Target Detection
Based on: Denoising Diffusion GAN with Unbalanced Optimal Transport
Adapted for 1D spectral data generation
"""

import math
import os
from pathlib import Path
from random import random
from functools import partial
from multiprocessing import cpu_count
import scipy.io as sio
import torch
import numpy as np

from torch import nn, einsum, Tensor
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader

from einops import rearrange, reduce

from accelerate import Accelerator

from tqdm.auto import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



# ============================================================================
# Helper Functions
# ============================================================================

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

def identity(t, *args, **kwargs):
    return t

def cycle(dl):
    while True:
        for data in dl:
            yield data

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

def normalize_to_neg_one_to_one(img):
    return img * 2 - 1

def unnormalize_to_zero_to_one(t):
    return (t + 1) * 0.5

# ============================================================================
# Dataset
# ============================================================================

class Dataset1D(Dataset):
    def __init__(self, tensor: Tensor):
        super().__init__()
        self.tensor = tensor.clone()

    def __len__(self):
        return len(self.tensor)

    def __getitem__(self, idx):
        return self.tensor[idx].clone()

# ============================================================================
# Network Building Blocks
# ============================================================================

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x

def Upsample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv1d(dim, default(dim_out, dim), 3, padding=1)
    )

def Downsample(dim, dim_out=None):
    return nn.Conv1d(dim, default(dim_out, dim), 4, 2, 1)

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.g * (x.shape[1] ** 0.5)

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = RMSNorm(dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)

# ============================================================================
# FiLM Condition Encoder (新增，用于目标引导)
# ============================================================================

class FiLMConditionEncoder(nn.Module):
    """
    FiLM 条件编码器：
        把目标光谱 target_center (维度 = 光谱长度 L) 映射为
        (gamma, beta)，维度 = 需要调制的通道数
    作用：对中间特征做逐通道的缩放与偏移，把生成方向拉向目标
    """
    def __init__(self, condition_dim, feature_dim, hidden_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feature_dim * 2)   # 同时输出 gamma 和 beta
        )
        # 小方差初始化：初始 FiLM 近似"恒等映射"，不破坏已有训练
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, condition):
        """
        Args:
            condition: [B, condition_dim]  目标中心光谱
        Returns:
            gamma: [B, feature_dim]
            beta:  [B, feature_dim]
        """
        params = self.mlp(condition)          # [B, feature_dim * 2]
        gamma, beta = params.chunk(2, dim=-1)
        return gamma, beta

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

# ============================================================================
# Style Modulation Layers (from StyleGAN)
# ============================================================================

class AdaptiveInstanceNorm1d(nn.Module):
    """Adaptive Instance Normalization for 1D signals"""
    def __init__(self, num_features, style_dim):
        super().__init__()
        self.norm = nn.InstanceNorm1d(num_features, affine=False)
        # Style modulation
        self.style_scale = nn.Linear(style_dim, num_features)
        self.style_shift = nn.Linear(style_dim, num_features)

    def forward(self, x, style):
        # x: (B, C, L)
        # style: (B, style_dim)
        normalized = self.norm(x)
        scale = self.style_scale(style).unsqueeze(2)  # (B, C, 1)
        shift = self.style_shift(style).unsqueeze(2)  # (B, C, 1)
        return scale * normalized + shift


class ConditionalStyleModulationBlock(nn.Module):
    """
    双路调制块：
        - AdaIN(style)   : 由隐变量 z 生成 style，控制样本多样性
        - FiLM(condition): 由 target_center 生成 (γ, β)，控制目标引导方向
    """
    def __init__(self, dim, dim_out, style_dim, condition_dim, groups=8):
        super().__init__()
        self.proj = nn.Conv1d(dim, dim_out, kernel_size=3, padding=1)

        # 通路一：多样性（z → style → AdaIN）
        self.adain = AdaptiveInstanceNorm1d(dim_out, style_dim)

        # 通路二：目标引导（target_center → FiLM）
        self.film = FiLMConditionEncoder(condition_dim, dim_out)

        self.act = nn.SiLU()

    def forward(self, x, style, condition):
        """
        x        : [B, dim, L]
        style    : [B, style_dim]
        condition: [B, condition_dim]   —— 目标光谱
        """
        x = self.proj(x)

        # 1) AdaIN：多样性
        x = self.adain(x, style)

        # 2) FiLM：目标引导（逐通道缩放 + 偏移）
        gamma, beta = self.film(condition)     # [B, dim_out]
        gamma = gamma[:, :, None]              # [B, dim_out, 1]
        beta  = beta[:, :, None]               # [B, dim_out, 1]
        x = gamma * x + beta

        x = self.act(x)
        return x
# class StyleModulationBlock(nn.Module):
#     """Block with style modulation for generator"""
#     def __init__(self, dim, dim_out, style_dim, groups=8):
#         super().__init__()
#         self.proj = nn.Conv1d(dim, dim_out, kernel_size=3, padding=1)
#         self.adain = AdaptiveInstanceNorm1d(dim_out, style_dim)
#         self.act = nn.SiLU()
#
#     def forward(self, x, style):
#         x = self.proj(x)
#         x = self.adain(x, style)
#         x = self.act(x)
#         return x

#
class ConditionalStyleResnetBlock(nn.Module):
    """
    带 FiLM 目标引导的 ResNet 块
    """
    def __init__(self, dim, dim_out, *, time_emb_dim=None,
                 style_dim=None, condition_dim=None, groups=8):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out)
        ) if exists(time_emb_dim) else None

        self.block1 = ConditionalStyleModulationBlock(
            dim, dim_out, style_dim, condition_dim)
        self.block2 = ConditionalStyleModulationBlock(
            dim_out, dim_out, style_dim, condition_dim)

        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None, style=None, condition=None):
        h = self.block1(x, style, condition)

        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            h = h + rearrange(time_emb, 'b c -> b c 1')

        h = self.block2(h, style, condition)
        return h + self.res_conv(x)

class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)

        self.to_out = nn.Sequential(
            nn.Conv1d(hidden_dim, dim, 1),
            RMSNorm(dim)
        )

    def forward(self, x):
        b, c, n = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) n -> b h c n', h=self.heads), qkv)

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        q = q * self.scale

        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)

        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c n -> b (h c) n', h=self.heads)
        return self.to_out(out)

# ============================================================================
# DDGAN Generator Network (with Style Modulation)
# ============================================================================

class DDGANGenerator1D(nn.Module):
    """
    DDGAN Generator for 1D spectral data
    Uses style modulation similar to StyleGAN architecture
    """
    def __init__(
            self,
            dim,
            init_dim=None,
            out_dim=None,
            dim_mults=(1, 2, 4, 8),
            channels=1,
            latent_dim=128,  # Style latent dimension
            condition_dim=192,
            resnet_block_groups=8,
            learned_sinusoidal_dim=16,
            sinusoidal_pos_emb_theta=10000,
            attn_dim_head=32,
            attn_heads=4
    ):
        super().__init__()

        self.channels = channels
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        input_channels = channels

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv1d(input_channels, init_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        # Time embeddings
        time_dim = dim * 4

        sinu_pos_emb = SinusoidalPosEmb(dim, theta=sinusoidal_pos_emb_theta)
        fourier_dim = dim

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # Style network (mapping network from latent z to style)
        style_dim = dim * 2
        self.style_mlp = nn.Sequential(
            nn.Linear(latent_dim, style_dim),
            nn.GELU(),
            nn.Linear(style_dim, style_dim),
            nn.GELU(),
            nn.Linear(style_dim, style_dim)
        )

        # Encoder (downsampling)
        self.downs = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                ConditionalStyleResnetBlock(  # ← 这里必须是 ResnetBlock
                    dim_in, dim_in,
                    time_emb_dim=time_dim,
                    style_dim=style_dim,
                    condition_dim=condition_dim),  # ← 必须传
                ConditionalStyleResnetBlock(
                    dim_in, dim_in,
                    time_emb_dim=time_dim,
                    style_dim=style_dim,
                    condition_dim=condition_dim),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                Downsample(dim_in, dim_out) if not is_last
                else nn.Conv1d(dim_in, dim_out, 3, padding=1)
            ]))

        # Middle
        mid_dim = dims[-1]
        self.mid_block1 = ConditionalStyleResnetBlock(
            mid_dim, mid_dim,
            time_emb_dim=time_dim,
            style_dim=style_dim,
            condition_dim=condition_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, LinearAttention(mid_dim)))
        self.mid_block2 = ConditionalStyleResnetBlock(
            mid_dim, mid_dim,
            time_emb_dim=time_dim,
            style_dim=style_dim,
            condition_dim=condition_dim)

        # Decoder (upsampling)
        self.ups = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(nn.ModuleList([
                ConditionalStyleResnetBlock(  # ← 同样替换
                    dim_out + dim_in, dim_out,
                    time_emb_dim=time_dim,
                    style_dim=style_dim,
                    condition_dim=condition_dim),
                ConditionalStyleResnetBlock(
                    dim_out + dim_in, dim_out,
                    time_emb_dim=time_dim,
                    style_dim=style_dim,
                    condition_dim=condition_dim),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                Upsample(dim_out, dim_in) if not is_last
                else nn.Conv1d(dim_out, dim_in, 3, padding=1)
            ]))

        default_out_dim = channels
        self.out_dim = default(out_dim, default_out_dim)

        self.final_res_block = ConditionalStyleResnetBlock(  # ← 替换
            dim * 2, dim,
            time_emb_dim=time_dim,
            style_dim=style_dim,
            condition_dim=condition_dim)
        self.final_conv = nn.Conv1d(dim, self.out_dim, 1)

    def forward(self, x, time, z, target_center):
        """
        Args:
            x             : [B, C, L] 带噪输入
            time          : [B] 时间步
            z             : [B, latent_dim]  隐变量（多样性）
            target_center : [B, condition_dim] 目标光谱（目标引导）
        """
        # style: 来自 z，控制多样性
        style = self.style_mlp(z)

        # 初始卷积
        x = self.init_conv(x)
        r = x.clone()

        # 时间嵌入
        t = self.time_mlp(time)

        h = []

        # 编码器：每个块都同时传 style 与 target_center
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t, style, target_center)
            h.append(x)

            x = block2(x, t, style, target_center)
            x = attn(x)
            h.append(x)

            x = downsample(x)

        # 中间层
        x = self.mid_block1(x, t, style, target_center)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t, style, target_center)

        # 解码器
        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t, style, target_center)

            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t, style, target_center)
            x = attn(x)

            x = upsample(x)

        # 输出头
        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t, style, target_center)
        x = self.final_conv(x)

        return x


# ============================================================================
# DDGAN Discriminator/Potential Network
# ============================================================================

class PotentialNetwork1D(nn.Module):
    """
    Potential Network D_phi for DDGAN
    Takes (x_{t-1}, x_t, t) as input and outputs a scalar potential value
    """
    def __init__(
            self,
            dim,
            init_dim=None,
            dim_mults=(1, 2, 4, 8),
            channels=1,
            resnet_block_groups=8,
            sinusoidal_pos_emb_theta=10000
    ):
        super().__init__()

        self.channels = channels
        # Input is x_{t-1} and x_t concatenated
        input_channels = channels * 2

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv1d(input_channels, init_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        # Time embeddings
        time_dim = dim * 4

        sinu_pos_emb = SinusoidalPosEmb(dim, theta=sinusoidal_pos_emb_theta)
        fourier_dim = dim

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # Standard ResNet blocks (no style modulation for discriminator)
        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        # Downsampling layers
        self.downs = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv1d(dim_in, dim_out, 3, padding=1)
            ]))

        # Middle
        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, LinearAttention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        # Output head - produces scalar potential
        self.final_block = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.final_pool = nn.AdaptiveAvgPool1d(1)
        self.final_linear = nn.Linear(mid_dim, 1)

    def forward(self, x_t_minus_1, x_t, time):
        """
        Args:
            x_t_minus_1: (B, C, L)
            x_t: (B, C, L)
            time: (B,)
        Returns:
            potential: (B,) scalar potential values
        """
        # Concatenate x_{t-1} and x_t
        x = torch.cat([x_t_minus_1, x_t], dim=1)

        # Initial conv
        x = self.init_conv(x)

        # Time embedding
        t = self.time_mlp(time)

        # Downsampling
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            x = downsample(x)

        # Middle
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        # Final processing
        x = self.final_block(x, t)
        x = self.final_pool(x)  # (B, C, 1)
        x = x.squeeze(-1)  # (B, C)
        x = self.final_linear(x)  # (B, 1)
        x = x.squeeze(-1)  # (B,)

        return x


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = nn.Conv1d(dim, dim_out, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) else None

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1')
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)

        return h + self.res_conv(x)


# ============================================================================
# UOT Loss Functions
# ============================================================================

class UOTLoss(nn.Module):
    """
    Unbalanced Optimal Transport Loss for DDGAN
    Implements the semi-dual formulation with divergence functions
    """
    def __init__(self, tau=1.0, divergence='softplus'):
        """
        Args:
            tau: weight for cost function c(x, y) = tau * ||x - y||^2
            divergence: 'softplus' or 'kl' for Psi functions
        """
        super().__init__()
        self.tau = tau
        self.divergence = divergence

    def psi_star_1(self, x):
        """Conjugate of divergence function Psi_1"""
        if self.divergence == 'softplus':
            # Psi*(x) = x - log(1 + exp(x)) for softplus
            return F.softplus(x) - x
        elif self.divergence == 'kl':
            # Psi*(x) = exp(x - 1) for KL
            return torch.exp(x - 1)
        else:
            raise ValueError(f"Unknown divergence: {self.divergence}")

    def psi_star_2(self, x):
        """Conjugate of divergence function Psi_2"""
        if self.divergence == 'softplus':
            return F.softplus(x) - x
        elif self.divergence == 'kl':
            return torch.exp(x - 1)
        else:
            raise ValueError(f"Unknown divergence: {self.divergence}")

    def cost_function(self, x, y):
        """Cost function c(x, y) = tau * ||x - y||^2"""
        return self.tau * torch.sum((x - y) ** 2, dim=[1, 2])

    def forward(self, x_t, x_0, x_t_minus_1_pred, x_t_minus_1_real, D_pred, D_real):
        """
        Compute UOT loss
        Args:
            x_t: current noisy state (B, C, L)
            x_0: predicted clean sample (B, C, L)
            x_t_minus_1_pred: predicted previous state (B, C, L)
            x_t_minus_1_real: real previous state (B, C, L)
            D_pred: potential for predicted samples (B,)
            D_real: potential for real samples (B,)
        """
        # Cost between x_t and predicted x_0
        cost_pred = self.cost_function(x_t, x_0)

        # Generator loss: min_G [ tau * c(x_t, x_0) - D(x_{t-1}, x_t, t) + Psi_1^*(-D) ]
        loss_G = torch.mean(
            cost_pred - D_pred + self.psi_star_1(-D_pred)
        )

        # Discriminator loss: min_D [ Psi_2^*(-D(real)) ] (maximizing D on real samples)
        loss_D = torch.mean(self.psi_star_2(-D_real))

        return loss_G, loss_D
# ============================================================================

# ============================================================================
# Spectral Angle Loss（数值稳定版）
# ============================================================================

def spectral_angle_loss(pred, target, eps=1e-8):
    """
    数值稳定的光谱角损失：1 - cos(pred, target)
    与 arccos 单调等价，但梯度有界；与检测阶段的 cosine 相似度同构。
    Args:
        pred   : [B, D]
        target : [B, D]
    Returns:
        标量损失，范围 [0, 2]
    """
    pred   = F.normalize(pred,   p=2, dim=1, eps=eps)
    target = F.normalize(target, p=2, dim=1, eps=eps)
    cos_sim = (pred * target).sum(dim=1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return (1.0 - cos_sim).mean()
# ============================================================================
# Diffusion Scheduler
# ============================================================================

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps, s=0.008):
    """cosine schedule as proposed in https://openreview.net/forum?id=-NEXDKk8gZ"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


# ============================================================================
# DDGAN Main Framework
# ============================================================================

class DDGAN1D(nn.Module):
    """
    Denoising Diffusion GAN for 1D Spectral Data
    with Unbalanced Optimal Transport
    """
    def __init__(
            self,
            generator: DDGANGenerator1D,
            potential: PotentialNetwork1D,
            *,
            seq_length,
            timesteps=1000,
            beta_schedule='cosine',
            auto_normalize=True,
            tau=1.0,
            divergence='softplus'
    ):
        super().__init__()
        self.generator = generator
        self.potential = potential
        self.channels = self.generator.channels
        self.latent_dim = self.generator.latent_dim

        self.seq_length = seq_length

        # Beta schedule for diffusion
        if beta_schedule == 'linear':
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f'unknown beta schedule {beta_schedule}')

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)

        # Helper function to register buffer
        register_buffer = lambda name, val: self.register_buffer(name, val.to(torch.float32))

        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)
        register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # Calculations for diffusion q(x_t | x_{t-1}) and others
        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        register_buffer('posterior_variance', posterior_variance)
        register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min=1e-20)))
        register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))

        # Normalization
        self.normalize = normalize_to_neg_one_to_one if auto_normalize else identity
        self.unnormalize = unnormalize_to_zero_to_one if auto_normalize else identity

        # UOT Loss
        self.uot_loss = UOTLoss(tau=tau, divergence=divergence)

    def predict_start_from_noise(self, x_t, t, noise):
        return (
                extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(self, x_start, x_t, t):
        """Compute q(x_{t-1} | x_t, x_0)"""
        posterior_mean = (
                extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    @autocast(enabled=False)
    def q_sample(self, x_start, t, noise=None):
        """Sample from q(x_t | x_0)"""
        noise = default(noise, lambda: torch.randn_like(x_start))

        return (
                extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def sample_x_t_minus_1(self, x_start, x_t, t):
        """Sample x_{t-1} from q(x_{t-1} | x_t, x_0)"""
        posterior_mean, posterior_variance, _ = self.q_posterior(x_start=x_start, x_t=x_t, t=t)
        noise = torch.randn_like(x_t)
        # No noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(x_t.shape[0], *((1,) * (len(x_t.shape) - 1)))
        return posterior_mean + nonzero_mask * torch.sqrt(posterior_variance) * noise

    @torch.no_grad()
    def p_sample(self, x, t, z=None, target_center=None):
        """
        单步去噪：x_t → x_{t-1}
        Args:
            x             : [B, C, L]  当前带噪样本
            t             : int        当前时间步（标量）
            z             : [B, latent_dim]  隐变量（多样性）；None 时随机采
            target_center : [B, L]     目标引导条件（必传）
        Returns:
            x_{t-1} : [B, C, L]
        """
        b, *_, device = *x.shape, x.device
        batched_times = torch.full((b,), t, device=device, dtype=torch.long)

        # 隐变量兜底
        if z is None:
            z = torch.randn(b, self.latent_dim, device=device)

        # 目标条件必传
        if target_center is None:
            raise ValueError("p_sample 需要 target_center（目标引导条件）")

        # 生成器预测 x0（4 个位置参数）
        x_0_pred = self.generator(x, batched_times, z, target_center)

        # 从 q(x_{t-1} | x_t, x_0_pred) 采样
        x_t_minus_1 = self.sample_x_t_minus_1(x_0_pred, x, batched_times)
        return x_t_minus_1


    @torch.no_grad()
    def sample(self, batch_size=16, z=None, target_center=None):
        """
        Args:
            batch_size    : int
            z             : [B, latent_dim] or None
            target_center : [L] 或 [1, L] 或 [B, L]   ★ 必传
        """
        seq_length, channels = self.seq_length, self.channels
        device = self.betas.device

        img = torch.randn(batch_size, channels, seq_length, device=device)

        if z is None:
            z = torch.randn(batch_size, self.latent_dim, device=device)

        if target_center is None:
            raise ValueError("sample 需要 target_center")

        # 广播到 batch 维度
        if isinstance(target_center, np.ndarray):
            target_center = torch.from_numpy(target_center).float()
        if target_center.dim() == 1:
            target_center = target_center.unsqueeze(0)
        target_center = target_center.expand(batch_size, -1).to(device)

        for t in tqdm(reversed(range(0, self.num_timesteps)),
                      desc='sampling loop time step',
                      total=self.num_timesteps):
            img = self.p_sample(img, t, z, target_center)   # ★ 传下去

        img = self.unnormalize(img)
        return img


    def compute_losses(self, x_0, z=None, target_center=None, sam_weight=0.0):
        """
        Compute generator and discriminator losses
        Args:
            x_0           : [B, C, L] 干净真实样本
            z             : [B, latent_dim] or None
            target_center : [B, L] 目标引导条件（你已有的 MLP 引导）
            sam_weight    : float  ★ 光谱角损失权重，0 表示禁用
        Returns:
            loss_G, loss_D
        """
        b, c, n = x_0.shape
        device = x_0.device

        # ★ 保存原始空间的 x_0（[0,1]），SAM 在原始空间算方向
        x_0_raw = x_0

        # 采样时间步
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()

        if z is None:
            z = torch.randn(b, self.latent_dim, device=device)

        if target_center is None:
            raise ValueError("compute_losses 需要 target_center（目标引导条件）")

        noise = torch.randn_like(x_0)

        # 前向扩散（normalize 之后）
        x_0_norm = self.normalize(x_0)
        x_t = self.q_sample(x_start=x_0_norm, t=t, noise=noise)

        # 生成器（内部用你现有的 MLP 引导注入 target_center）
        x_0_pred_norm = self.generator(x_t, t, z, target_center)   # 4 个位置参数

        x_t_minus_1_pred = self.sample_x_t_minus_1(x_0_pred_norm, x_t, t)
        x_t_minus_1_real = self.sample_x_t_minus_1(x_0_norm, x_t, t)

        D_pred = self.potential(x_t_minus_1_pred, x_t, t)
        D_real = self.potential(x_t_minus_1_real, x_t, t)

        loss_G, loss_D = self.uot_loss(
            x_t, x_0_pred_norm,
            x_t_minus_1_pred, x_t_minus_1_real,
            D_pred, D_real)

        # ★ 光谱角损失：转回 [0,1] 原始空间再算方向
        if sam_weight > 0.0:
            x_0_pred_raw = self.unnormalize(x_0_pred_norm)  # (x+1)/2
            sam = spectral_angle_loss(
                x_0_pred_raw.view(b, -1),
                x_0_raw.view(b, -1))
            loss_G = loss_G + sam_weight * sam

        return loss_G, loss_D

# ============================================================================
# Trainer Class
# ============================================================================

class TrainerDDGAN1D(object):
    """
    Trainer for DDGAN1D model
    """

    def __init__(
            self,
            ddgan_model,
            dataset,
            *,
            train_batch_size=16,
            gradient_accumulate_every=1,
            train_lr_g=1e-4,
            train_lr_d=1e-4,
            train_num_steps=100000,
            adam_betas=(0.9, 0.99),
            save_and_sample_every=1000,
            num_samples=25,
            results_folder='./results',
            amp=False,
            mixed_precision_type='fp16',
            split_batches=True,
            max_grad_norm=1.,
            target_center=None,  # 你已经有
            sam_weight=0.0,  # ★ 新增
    ):

        super().__init__()
        if target_center is None:
            raise ValueError("TrainerDDGAN1D 需要 target_center 做目标引导")
        if isinstance(target_center, np.ndarray):
            target_center = torch.from_numpy(target_center).float()
        if target_center.dim() == 1:
            target_center = target_center.unsqueeze(0)   # [1, L]
        self.target_center = target_center
        self.sam_weight = sam_weight
        # Accelerator
        self.accelerator = Accelerator(
            split_batches=split_batches,
            mixed_precision=mixed_precision_type if amp else 'no'
        )

        # Model
        self.model = ddgan_model
        self.channels = ddgan_model.channels

        # Sampling and training hyperparameters
        self.num_samples = num_samples
        self.save_and_sample_every = save_and_sample_every

        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every
        self.max_grad_norm = max_grad_norm

        self.train_num_steps = train_num_steps

        # Dataset and dataloader
        dl = DataLoader(dataset, batch_size=train_batch_size, shuffle=True, pin_memory=True, num_workers=0)
        dl = self.accelerator.prepare(dl)
        self.dl = cycle(dl)

        # Separate optimizers for generator and discriminator
        self.opt_g = Adam(ddgan_model.generator.parameters(), lr=train_lr_g, betas=adam_betas)
        self.opt_d = Adam(ddgan_model.potential.parameters(), lr=train_lr_d, betas=adam_betas)

        # Results folder
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True)

        # Step counter state
        self.step = 0

        # Prepare model, optimizers with accelerator
        self.model, self.opt_g, self.opt_d = self.accelerator.prepare(self.model, self.opt_g, self.opt_d)

    @property
    def device(self):
        return self.accelerator.device

    def save(self, milestone):
        if not self.accelerator.is_local_main_process:
            return
        data = {
            'step': self.step,
            'generator': self.accelerator.get_state_dict(self.model.generator),
            'potential': self.accelerator.get_state_dict(self.model.potential),
            'opt_g': self.opt_g.state_dict(),
            'opt_d': self.opt_d.state_dict(),
            'target_center': self.target_center.cpu(),  # ★ 保存
            'seq_length': self.model.seq_length,  # ★ 顺便保存
            'sam_weight': self.sam_weight,
            'scaler': self.accelerator.scaler.state_dict()
            if exists(self.accelerator.scaler) else None,
        }
        os.makedirs('./pth', exist_ok=True)
        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        accelerator = self.accelerator
        device = accelerator.device

        data = torch.load(str(self.results_folder / f'model-{milestone}.pt'), map_location=device)

        generator = self.accelerator.unwrap_model(self.model.generator)
        potential = self.accelerator.unwrap_model(self.model.potential)

        generator.load_state_dict(data['generator'])
        potential.load_state_dict(data['potential'])

        self.step = data['step']
        self.opt_g.load_state_dict(data['opt_g'])
        self.opt_d.load_state_dict(data['opt_d'])

        if exists(self.accelerator.scaler) and exists(data['scaler']):
            self.accelerator.scaler.load_state_dict(data['scaler'])

    def train(self):
        accelerator = self.accelerator
        device = accelerator.device

        with tqdm(initial=self.step, total=self.train_num_steps,
                  disable=not accelerator.is_main_process) as pbar:

            while self.step < self.train_num_steps:
                total_loss_g = 0.
                total_loss_d = 0.

                for _ in range(self.gradient_accumulate_every):
                    data = next(self.dl).to(device)
                    b = data.size(0)

                    # ★ 广播 target_center 到当前 batch
                    tc = self.target_center.to(device).expand(b, -1)

                    with self.accelerator.autocast():
                        # ★ 传入 target_center
                        loss_g, loss_d = self.model.compute_losses(
                            data, target_center=tc,sam_weight=self.sam_weight)
                        loss_g = loss_g / self.gradient_accumulate_every
                        loss_d = loss_d / self.gradient_accumulate_every
                        total_loss_g += loss_g.item()
                        total_loss_d += loss_d.item()

                    self.accelerator.backward(loss_d)
                    self.accelerator.backward(loss_g)

                pbar.set_description(
                    f'loss_g: {total_loss_g:.4f}, loss_d: {total_loss_d:.4f}')
                accelerator.wait_for_everyone()

                all_params = (list(self.model.generator.parameters())
                              + list(self.model.potential.parameters()))
                accelerator.clip_grad_norm_(all_params, self.max_grad_norm)

                self.opt_g.step()
                self.opt_d.step()
                self.opt_g.zero_grad()
                self.opt_d.zero_grad()

                accelerator.wait_for_everyone()
                self.step += 1

                if self.step != 0 and self.step % self.save_and_sample_every == 0:
                    self.save(self.step)

                pbar.update(1)

        accelerator.print('training complete')


# ============================================================================
# High-level Training and Generation Functions
# ============================================================================

def train_ddgan(train_data, datasetname, target_center=None,
                sam_weight=0.2, save=False):
    """
    Args:
        train_data    : [N, C, L]
        datasetname   : str
        target_center : [L0] 或 [1, L0]  目标光谱
                        （若与 train_data 波段数不一致，自动对齐）
        sam_weight    : float  光谱角损失权重
        save          : bool
    """
    dataset = Dataset1D(train_data)
    seq_length = train_data.shape[2]            # ← 生成器要用的目标维度

    # ==================== ★ 关键：对齐 target_center ====================
    if target_center is None:
        target_center = train_data.mean(dim=0).squeeze(0)   # [L] 天然对齐
        print(f"[warn] 未提供 target_center，使用训练集均值: {target_center.shape}")
    else:
        if isinstance(target_center, np.ndarray):
            target_center = torch.from_numpy(target_center).float()
        target_center = target_center.flatten()             # [L0]

        L0 = target_center.shape[0]
        if L0 < seq_length:
            # 与 TransformFeatureDimensions 行为一致：用最后一个波段值填充
            pad = target_center[-1].expand(seq_length - L0)
            target_center = torch.cat([target_center, pad], dim=0)
            print(f"[info] target_center 从 {L0} 填充到 {seq_length}")
        elif L0 > seq_length:
            target_center = target_center[:seq_length]
            print(f"[info] target_center 从 {L0} 截断到 {seq_length}")
        else:
            print(f"[info] target_center shape = {target_center.shape}")

    # ==================== 生成器 ====================
    generator = DDGANGenerator1D(
        dim=128,
        dim_mults=(1, 2, 4, 8),
        channels=1,
        latent_dim=128,
        condition_dim=seq_length,     # ← 必须和 train_data 波段数一致
    )

    potential = PotentialNetwork1D(
        dim=128,
        dim_mults=(1, 2, 4, 8),
        channels=1
    )

    ddgan = DDGAN1D(
        generator,
        potential,
        seq_length=seq_length,
        timesteps=1000,
        tau=1.0,
        divergence='softplus'
    )

    trainer = TrainerDDGAN1D(
        ddgan,
        dataset=dataset,
        train_batch_size=32,
        train_lr_g=1e-4,
        train_lr_d=1e-4,
        train_num_steps=2000,
        gradient_accumulate_every=2,
        amp=True,
        target_center=target_center,
        sam_weight=sam_weight,
    )

    trainer.train()

    if save:
        torch.save({
            'generator': generator.state_dict(),
            'potential': potential.state_dict(),
            'target_center': target_center,   # ← 已对齐到 seq_length
            'seq_length': seq_length,
            'sam_weight': sam_weight,
        }, f'./pth/ddgan_{datasetname}_use_{train_data.shape[0]}_sample.pt')

    return generator


def gen_newsample_ddgan(generator_model, datasetname, seq_length,
                        gen_sample_nums, target_num, device,
                        target_center=None, save=False):
    """
    Args:
        generator_model : 训练好的 DDGANGenerator1D
        ...
        target_center   : [L] 或 [1, L]  目标光谱 ★ 必传
    """
    generator_model = generator_model.to(device)

    potential = PotentialNetwork1D(
        dim=128, dim_mults=(1, 2, 4, 8), channels=1
    ).to(device)

    ddgan = DDGAN1D(
        generator_model, potential,
        seq_length=seq_length,
        timesteps=1000, tau=1.0, divergence='softplus'
    ).to(device)

    if target_center is None:
        raise ValueError("gen_newsample_ddgan 需要 target_center")

    if isinstance(target_center, np.ndarray):
        target_center = torch.from_numpy(target_center).float()
    target_center = target_center.to(device)

    # ★ 传入 target_center
    sampled_seq = ddgan.sample(batch_size=gen_sample_nums,
                               target_center=target_center)
    sampled_seq = sampled_seq.squeeze(1)              # [N, L]

    if save:
        save_numpy = sampled_seq.cpu().numpy()
        np.save(f"./dataset/data/From_{target_num}_{datasetname}"
                f"_GenSample_{gen_sample_nums}.npy", save_numpy)

    return sampled_seq
