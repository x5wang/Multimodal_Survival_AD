'''
 * Copyright (c) 2021, salesforce.com, inc.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 * For full license pet, see LICENSE.txt file in the repo root or https://opensource.org/licenses/BSD-3-Clause
'''

from functools import partial
from models.vit import VisionTransformer3D, VisionTransformerFusion, VisionTransformerFusionSurface, VisionTransformerFusionOnly, interpolate_pos_embed3d, interpolate_pos_embed
from torch.nn import TransformerEncoder, TransformerEncoderLayer


import torch
import torch.nn.functional as F
from torch import nn

import numpy as np
import random
import os
import scipy.io as spio
from torch.nn import Identity
from einops import rearrange

# PyCox DeepSurv loss (Breslow partial likelihood, same as standalone DeepSurv baseline)
from pycox.models import CoxPH

abspath = os.path.abspath(os.path.dirname(__file__))


def get_neighs_order(adj_mat_order, rotated=0):
    neigh_orders = np.zeros((len(adj_mat_order), 7))
    neigh_orders[:,0:6] = adj_mat_order-1
    neigh_orders[:,6] = np.arange(len(adj_mat_order))
    neigh_orders = np.ravel(neigh_orders).astype(np.int64)
    return neigh_orders

def load_conv_params(max_level,min_level):
    conv_params_list = []
    ico_order_dir = os.path.join('/ifs/loni/faculty/shi/spectrum/Student_2020/huangshuo/multimodel/SwinUNETR/surfaceconvolution','aux_data/ico_orders')
    for i in range(min_level,max_level+1):
        adj_mat_order = spio.loadmat(os.path.join(ico_order_dir,f'ico_order_{i}.mat'))
        conv_params_list.append([get_neighs_order(adj_mat_order['adj_mat_order']),])
    conv_params_list.reverse()
    return conv_params_list

def load_patch_order_csv():
    """
    Load patch index CSV file as numpy array.

    Args:
        path (str): Path to the CSV file.

    Returns:
        np.ndarray: Patch order array of shape (M, N) with integer vertex indices.
    """
    # Update this path to your local path if needed
    patch_order = np.loadtxt('/ifs/loni/faculty/shi/spectrum/Student_2020/huangshuo/multimodel/SwinUNETR/surfaceconvolution/surfaceViT/aux_data/ico_patches/ico_6_base_1_patches.csv', delimiter=',', dtype=int)
    return torch.from_numpy(patch_order)

def cox_loss(risk_pred, time_value, event_observed):
    """
    Cox Proportional Hazards Loss (Negative Log Partial Likelihood)
    """
    # risk_pred: (B, 1)
    # time_value: (B,)
    # event_observed: (B,)
    
    # Sort by time (descending)
    order = torch.argsort(time_value, descending=True)
    risk_pred = risk_pred[order]
    event_observed = event_observed[order]
    
    # Calculate log cumulative sum of exp(risk)
    risk_exp = torch.exp(risk_pred)
    risk_cumsum = torch.cumsum(risk_exp, dim=0) 
    log_risk_cumsum = torch.log(risk_cumsum)
    
    # Calculate loss: - sum(event * (risk - log_sum_exp))
    loss = -torch.sum(event_observed.view(-1, 1) * (risk_pred - log_risk_cumsum))
    
    # Normalize by number of events
    num_events = torch.sum(event_observed)
    if num_events > 0:
        loss = loss / num_events
        
    return loss

def concordance_loss(risk_pred, time_value, event_observed, sigma=0.1):
    """
    Differentiable approximation to the Concordance Index.
    
    Unlike ranking loss (which uses ReLU and has zero gradient once pairs are
    correctly ranked by the margin), this uses a sigmoid approximation that
    always provides gradient -- just smaller for well-separated pairs.
    This prevents the plateau effect seen with Cox loss alone.
    
    Args:
        risk_pred: (B, 1) predicted risk scores
        time_value: (B,) observed times
        event_observed: (B,) event indicators (1=event, 0=censored)
        sigma: temperature for sigmoid sharpness (anneal from 1.0 -> 0.1 over training)
    """
    risk_pred = risk_pred.view(-1)
    time_value = time_value.view(-1)
    event_observed = event_observed.view(-1)
    
    if risk_pred.shape[0] <= 1:
        return torch.tensor(0.0, device=risk_pred.device, requires_grad=True)
    
    # Comparable pairs: subject i had event AND t_i < t_j
    # For these pairs, risk_i should be > risk_j (higher risk = shorter survival)
    comparable = (time_value.unsqueeze(0) < time_value.unsqueeze(1)) & \
                 (event_observed.unsqueeze(0) == 1)
    
    # diff[i,j] = risk_i - risk_j; we want this to be positive for comparable pairs
    diff = risk_pred.unsqueeze(0) - risk_pred.unsqueeze(1)
    
    # Smooth approximation: sigmoid(diff / sigma) ~ 1 when risk_i >> risk_j
    concordant = torch.sigmoid(diff / sigma)
    
    num_comparable = comparable.sum()
    if num_comparable > 0:
        loss = 1.0 - (concordant * comparable.float()).sum() / num_comparable
    else:
        loss = torch.tensor(0.0, device=risk_pred.device, requires_grad=True)
    
    return loss

def cosine_align_loss(x, y):
    """
    Simple cosine similarity alignment loss.
    
    Replaces VICReg which had internal coefficients (sim=25, std=25) that made
    the raw loss enormous and whose variance-preservation term directly conflicted
    with the survival objective (VICReg pushes embeddings apart, Cox pulls 
    same-risk subjects together).
    
    Cosine alignment preserves MRI-PET correspondence without fighting survival learning.
    """
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    return 1.0 - (x * y).sum(dim=-1).mean()


class IcoPatchEmbed(nn.Module):
    def __init__(self, patch_order):  # patch_order: M x P
        super().__init__()
        self.register_buffer('patch_order', patch_order)  # shape: [M, P]

    def forward(self, x):  # x: [B, C, N]
        B, C, N = x.shape
        M, P = self.patch_order.shape
        x_patches = x[:, :, self.patch_order]  # [B, C, M, P]
        x_patches = x_patches.permute(0, 2, 3, 1)  # [B, M, P, C]
        x_patches = x_patches.reshape(B, M, P * C)  # [B, M, P*C]
        return x_patches

class ViTForIco(nn.Module):
    def __init__(self, patch_dim, num_patches, embed_dim=128, depth=6, 
                 nhead=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(patch_dim, embed_dim)
        
        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Correct positional encoding: (1, num_patches + 1_for_cls, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # Actually use depth!
        encoder_layer = TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm is more stable for training
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=depth)
        
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):  # x: [B, M, patch_dim]
        B, M, _ = x.shape
        x = self.proj(x)  # [B, M, embed_dim]
        
        # Append learnable CLS token
        cls = self.cls_token.expand(B, -1, -1)  # [B, 1, embed_dim]
        x = torch.cat([x, cls], dim=1)  # [B, M+1, embed_dim]
        
        # Add positional encoding
        x = x + self.pos_embed[:, :M + 1, :]
        
        # Multi-layer transformer
        x = self.encoder(x)  # [B, M+1, embed_dim]
        x = self.norm(x)
        
        return x  # Last token ([:, -1, :]) is the CLS token
    
class IcoPatchUnembed(nn.Module):
    def __init__(self, patch_order, reduction='mean'):
        super().__init__()
        self.register_buffer('patch_order', patch_order)  # [M, P]
        self.reduction = reduction

    def forward(self, x_patch, N):  # x_patch: [B, M, P*C], N: total number of vertices
        B, M, PC = x_patch.shape
        P = self.patch_order.shape[1]
        C = PC // P
        x_patch = x_patch.reshape(B, M, P, C)  # [B, M, P, C]

        # Flatten all (M, P) pairs to assign values to vertices
        idx = self.patch_order.view(-1)  # [M*P]
        idx = idx.unsqueeze(0).repeat(B, 1)  # [B, M*P]
        val = x_patch.view(B, M * P, C)  # [B, M*P, C]

        output = torch.zeros(B, N, C, device=x_patch.device)
        count = torch.zeros(B, N, 1, device=x_patch.device)

        output.scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, C), val)
        count.scatter_add_(1, idx.unsqueeze(-1), torch.ones_like(val[..., :1]))

        output = output / (count + 1e-6) if self.reduction == 'mean' else output
        return output.permute(0, 2, 1)  # [B, C, N]
    

class ConcatFusion(nn.Module):
    """
    Concatenation-based fusion (ablation replacement for cross-attention).
    
    Concatenates MRI and PET patch embeddings along the feature dimension,
    then projects back to the original dimension. This serves as a simple
    baseline to quantify the contribution of cross-attention in the fusion stage.
    
    Input:  mri_embeds [B, M, D], pet_embeds [B, M, D]
    Output: fused [B, M, D]  (same shape as cross-attention fusion output)
    """
    def __init__(self, embed_dim, depth=None, num_heads=None, dropout=0.1):
        super().__init__()
        # depth and num_heads accepted for API compat but unused
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
    
    def forward(self, mri_embeds, pet_embeds):
        # mri_embeds: [B, M, D], pet_embeds: [B, M, D]
        fused = torch.cat([mri_embeds, pet_embeds], dim=-1)  # [B, M, 2*D]
        fused = self.proj(fused)  # [B, M, D]
        return fused


class SurvivalALBEF3D(nn.Module):
    def __init__(self,
                 patch_size = 32,
                 config = None,    
                 init_deit = True,
                 class_num = 3
                 ):
        super().__init__()
        
        self.patch_size = patch_size
        self.class_num = class_num

        embed_dim = config['embed_dim']
        vision_width = config['vision_width']
        depth = config['depth']
        num_heads = config['num_heads']

        patch_order = load_patch_order_csv()
        print("patch_order", patch_order.shape)
        self.patch_dim = patch_order.shape[1]*2 # 2 channels per modality

        self.im2patch = IcoPatchEmbed(patch_order)
        self.patch2im = IcoPatchUnembed(patch_order)

        # Encoders
        self.mri_encoder = ViTForIco(self.patch_dim, num_patches=patch_order.shape[0],
                            embed_dim=vision_width, depth=depth)
        self.pet_encoder = ViTForIco(self.patch_dim, num_patches=patch_order.shape[0],
                            embed_dim=vision_width, depth=depth)

        # Projections for Alignment (now cosine-based, simpler projector suffices)
        self.mri_proj = nn.Sequential(
            nn.Linear(vision_width, vision_width),
            nn.LayerNorm(vision_width),
            nn.GELU(),
            nn.Linear(vision_width, embed_dim),
        )
        self.pet_proj = nn.Sequential(
            nn.Linear(vision_width, vision_width),
            nn.LayerNorm(vision_width),
            nn.GELU(),
            nn.Linear(vision_width, embed_dim)
        )

        # Decoders for Reconstruction
        # Simple linear decoder from embedding back to patch size
        self.mri_decoder = nn.Linear(vision_width, self.patch_dim)
        self.pet_decoder = nn.Linear(vision_width, self.patch_dim)

        # Fusion for Survival Prediction
        fusion_type = config.get('fusion_type', 'cross_attention')
        self.fusion_type = fusion_type
        if fusion_type == 'concat':
            # Ablation: simple concatenation + projection (no cross-attention)
            self.modal_fusion = ConcatFusion(embed_dim=vision_width, dropout=config.get('dropout', 0.1))
            print(f"[Fusion] Using CONCATENATION fusion (ablation)")
        else:
            # Default: cross-attention fusion
            self.modal_fusion = VisionTransformerFusionSurface(depth=depth, num_heads=num_heads, embed_dim=vision_width)
            print(f"[Fusion] Using CROSS-ATTENTION fusion")
        
        # Survival Head: Deeper with dropout and residual-like structure
        # The original 2-layer head was too simple to capture non-linear risk patterns
        self.survival_head = nn.Sequential(
            nn.Linear(vision_width, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

        # Sigma for concordance loss -- will be annealed during training
        self.register_buffer('concordance_sigma', torch.tensor(1.0))

        # PyCox CoxPH model wrapper for DeepSurv loss computation.
        # Uses the same Breslow partial likelihood as the standalone DeepSurv baseline.
        # CoxPH wraps a net but .loss() only needs predictions; net ref is for API compat.
        self._coxph = CoxPH(self.survival_head)

    def forward(self, mri, pet, time, event, alpha=0.5, beta=0.5, gamma=1.0, delta=2.0, epsilon=1.0):
        """
        Forward pass with all loss computations.
        
        Args:
            mri, pet: input modalities
            time: survival times
            event: event indicators
            alpha: reconstruction loss weight
            beta: alignment loss weight
            gamma: cox loss weight
            delta: concordance loss weight
            epsilon: DeepSurv (pycox CoxPH) loss weight
            
        Returns:
            loss, loss_cox, loss_conc, loss_deepsurv, loss_align, loss_recon
        """
        
        # --- 1. Encode ---
        mri_patch = self.im2patch(mri) # [B, M, P*C]
        mri_embeds = self.mri_encoder(mri_patch) # [B, M+1, D]
        mri_feat = mri_embeds[:, -1, :] # Use the pooled token (last one) for global alignment

        pet_patch = self.im2patch(pet) # [B, M, P*C]
        pet_embeds = self.pet_encoder(pet_patch) # [B, M+1, D]
        pet_feat = pet_embeds[:, -1, :] # Use the pooled token (last one) for global alignment

        # --- 2. Reconstruction Loss ---
        # Reconstruct patches from patch embeddings (excluding the pooled token)
        mri_recon = self.mri_decoder(mri_embeds[:, :-1, :]) # [B, M, P*C]
        pet_recon = self.pet_decoder(pet_embeds[:, :-1, :]) # [B, M, P*C]
        
        loss_recon_mri = F.mse_loss(mri_recon, mri_patch)
        loss_recon_pet = F.mse_loss(pet_recon, pet_patch)
        loss_recon = (loss_recon_mri + loss_recon_pet) / 2

        # --- 3. Alignment Loss (Cosine Similarity) ---
        mri_proj = self.mri_proj(mri_feat)
        pet_proj = self.pet_proj(pet_feat)
        loss_align = cosine_align_loss(mri_proj, pet_proj)

        # --- 4. Survival Prediction ---
        fusion_out = self.modal_fusion(mri_embeds[:, :-1, :], pet_embeds[:, :-1, :])
        fusion_cls = fusion_out.mean(dim=1)
        
        risk_score = self.survival_head(fusion_cls)

        # 4a. Cox Loss (custom implementation)
        loss_cox = cox_loss(risk_score, time, event)

        # 4b. Concordance Loss (differentiable C-index approximation)
        loss_conc = concordance_loss(risk_score, time, event, sigma=self.concordance_sigma.item())

        # 4c. DeepSurv Loss (PyCox CoxPH -- Breslow partial likelihood)
        # CoxPH.loss expects: (log_hazard_predictions, event_indicators, durations)
        # This is the same loss used in the standalone DeepSurv baseline notebook.
        loss_deepsurv = self._coxph.loss(1-risk_score, event, time)

        # Total Loss
        # gamma: cox weight, delta: concordance weight, epsilon: deepsurv weight,
        # beta: align weight, alpha: recon weight
        loss = ((gamma * loss_cox) + (delta * loss_conc) + (epsilon * loss_deepsurv)
                + (beta * loss_align) + (alpha * loss_recon))

        return loss, loss_cox, loss_conc, loss_deepsurv, loss_align, loss_recon
    
    def feature_extract(self, mri, pet):
        mri_patch = self.im2patch(mri)
        pet_patch = self.im2patch(pet)
        mri_embeds = self.mri_encoder(mri_patch)
        pet_embeds = self.pet_encoder(pet_patch)
        fusion_out = self.modal_fusion(mri_embeds[:, :-1, :], pet_embeds[:, :-1, :])
        return mri_embeds, pet_embeds, fusion_out
