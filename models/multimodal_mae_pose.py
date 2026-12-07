# -*- coding: utf-8 -*-
"""
Single-frame (2D) Multi-Modal MAE
- Input: Single-frame heatmaps (no temporal dimension), each modality uses Conv2d to extract patches
- Shared Encoder, modality-specific Decoders for MAE reconstruction
- Compatible with original training scripts: preserves build_heatmap_mae(config, cfg=None) factory function name
- Additional encode_tokens() for downstream frame-by-frame cross-attn

Notes:
- Ignores temporal_patch_size and seq_len in config (no temporal modeling)
- reconstruct_full() returns each modality as [B, H, W] for easy visualization tool processing
"""

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def trunc_normal_(tensor, std=0.02):
    nn.init.trunc_normal_(tensor, std=std)


# -------------------------------
# 2D Input Adapter (Single-Frame)
# -------------------------------

class HeatmapInputAdapter2D(nn.Module):
    """
    Single-frame 2D heatmap -> patch tokens
    Input:  x [B,H,W] or [B,1,H,W]
    Output: tokens [B, L, D], where L = (H_pad/ph) * (W_pad/pw)
    """
    def __init__(
        self,
        modality_name: str,
        patch_size: Union[int, Tuple[int, int]] = 16,
        embed_dim: int = 512,
        img_size: Tuple[int, int] = (128, 128),
    ):
        super().__init__()
        self.modality_name = modality_name
        if isinstance(patch_size, tuple):
            self.patch_h, self.patch_w = int(patch_size[0]), int(patch_size[1])
        else:
            self.patch_h = self.patch_w = int(patch_size)
        self.embed_dim = int(embed_dim)

        # 2D patch embedding
        self.proj = nn.Conv2d(
            in_channels=1,
            out_channels=self.embed_dim,
            kernel_size=(self.patch_h, self.patch_w),
            stride=(self.patch_h, self.patch_w),
        )

        # Fixed grid size like old version - ensure all modalities have 64 tokens
        self.num_patches_h = 8  # Fixed to 8 patches in height
        self.num_patches_w = 8  # Fixed to 8 patches in width
        self.num_patches = 64   # Fixed total tokens per frame

        # Calculate target size based on fixed grid
        self.target_h = self.patch_h * self.num_patches_h
        self.target_w = self.patch_w * self.num_patches_w

        # Register learnable position embedding in __init__ (managed by AdamW)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, self.embed_dim))
        trunc_normal_(self.pos_embed, std=0.02)
        print(f"[INIT] {self.modality_name}: Fixed grid {self.num_patches_h}x{self.num_patches_w}, "
              f"target size ({self.target_h}, {self.target_w}), total tokens: {self.num_patches}")

    def _get_padding(self, H: int, W: int):
        # Use fixed target size like old version
        tgt_h, tgt_w = self.target_h, self.target_w
        pad_h = max(0, tgt_h - H)
        pad_w = max(0, tgt_w - W)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        return pad_left, pad_right, pad_top, pad_bottom

    def forward(self, x: torch.Tensor, mask_ratio: float = 0.0):
        # 统一为 [B,1,H,W]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        B, C, H, W = x.shape
        assert C == 1, f"{self.modality_name}: expected 1-channel, got C={C}"
        # print(f"[DEBUG] {self.modality_name}: Input size H={H}, W={W}")

        # padding to fixed grid size
        pad_left, pad_right, pad_top, pad_bottom = self._get_padding(H, W)
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), value=0)

        H_pad, W_pad = H + pad_top + pad_bottom, W + pad_left + pad_right
        device = x.device

        # Extract patches -> tokens
        x = self.proj(x)                # [B, D, H', W']
        x = x.flatten(2).transpose(1, 2)  # [B, L(=64), D]
        x = x + self.pos_embed           # Use pre-registered position embedding

        mask = ids_restore = None
        if mask_ratio > 0:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)

        info = dict(
            H=H, W=W,
            H_pad=H_pad, W_pad=W_pad,
            pad=(pad_left, pad_right, pad_top, pad_bottom),
            num_h=self.num_patches_h,  # Fixed grid size
            num_w=self.num_patches_w,  # Fixed grid size
            patch_h=self.patch_h,
            patch_w=self.patch_w,
            L=self.num_patches,  # Fixed total tokens
        )
        return x, mask, ids_restore, info

    @staticmethod
    def random_masking(x: torch.Tensor, mask_ratio: float):
        B, L, D = x.shape
        keep = int(L * (1 - mask_ratio))
        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :keep]
        mask = torch.ones([B, L], device=x.device, dtype=x.dtype)
        mask.scatter_(1, ids_keep, 0)
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).repeat(1, 1, D))
        return x_masked, mask, ids_restore


# -----------------------------------
# Multi-Modal Single-Frame MAE (2D)
# -----------------------------------



class Keypoint3DHead(nn.Module):
    """
    3D关键点回归头：
    - 输入: 融合的空间特征 [B, C_total, 8, 8]
    - 输出: 3D关键点 [B, J, 3]
    """
    def __init__(self, in_channels: int, num_joints: int = 22, hidden_dim: int = 512):
        super().__init__()
        self.num_joints = int(num_joints)
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(hidden_dim, self.num_joints * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_total, 8, 8]
        x = self.reduce(x)
        x = self.head(x)             # [B, hidden_dim, 1, 1]
        x = x.flatten(1)             # [B, hidden_dim]
        x = self.fc(x)               # [B, J*3]
        x = x.view(x.shape[0], self.num_joints, 3)  # [B, J, 3]
        return x

class MultiModalMaskEncoder2D(nn.Module):
    """
    Single-frame MultiMAE:
    - concat all modalities' masked tokens -> shared Encoder
    - Each modality has its own Decoder for MAE reconstruction
    - encode_tokens(): encode without mask, for downstream frame-by-frame cross-attn as K/V
    """
    def __init__(
        self,
        embed_dim: int = 512,
        decoder_embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        num_decoder_layers: int = 2,
        mlp_dim: int = 2048,
        dropout: float = 0.0,
        mask_ratio: float = 0.85,
        modalities: Optional[List[str]] = None,
        img_sizes: Optional[Dict[str, Tuple[int, int]]] = None,
        patch_sizes: Optional[Dict[str, Union[int, Tuple[int, int]]]] = None,
        use_pose3d_head: bool = False,

        cfg=None,
    ):
        super().__init__()
        if modalities is None:
            modalities = ['front', 'bird', 'side', 'doppler']
        self.modalities = modalities
        self.embed_dim = embed_dim
        self.decoder_embed_dim = decoder_embed_dim
        self.mask_ratio = mask_ratio
        self.cfg = cfg

        default_img_sizes = {
            'doppler': (128, 128),
            'bird':    (128, 128),
            'front':   (128, 64),  # Fixed to 64 width like old version
            'side':    (128, 64),  # Fixed to 64 width like old version
        }
        if img_sizes is not None:
            default_img_sizes.update(img_sizes)

        default_patch_sizes = {
            'doppler': (16, 16),
            'bird':    (16, 16),
            'front':   (16, 8),
            'side':    (16, 8),
        }
        if patch_sizes is not None:
            default_patch_sizes.update(patch_sizes)

        # Input adapters
        self.input_adapters = nn.ModuleDict()
        for m in modalities:
            self.input_adapters[m] = HeatmapInputAdapter2D(
                modality_name=m,
                patch_size=default_patch_sizes[m],
                embed_dim=embed_dim,
                img_size=default_img_sizes[m],
            )

        # Shared Encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=mlp_dim, dropout=dropout,
            batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # Modality-specific Decoders
        self.encoder_to_decoder = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_tokens = nn.ParameterDict()
        self.decoder_pos_embeds = nn.ParameterDict()
        self.decoders = nn.ModuleDict()
        self.pred_heads = nn.ModuleDict()

        for m in modalities:
            self.mask_tokens[m] = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
            nn.init.normal_(self.mask_tokens[m], std=0.02)

            # Register decoder position embeddings in __init__ (managed by AdamW)
            L = self.input_adapters[m].num_patches  # Fixed 64 tokens
            pe = nn.Parameter(torch.zeros(1, L, decoder_embed_dim))
            nn.init.normal_(pe, std=0.02)
            self.decoder_pos_embeds[m] = pe

            dec_layer = nn.TransformerEncoderLayer(
                d_model=decoder_embed_dim, nhead=num_heads,
                dim_feedforward=mlp_dim, dropout=dropout,
                batch_first=True, activation='gelu'
            )
            self.decoders[m] = nn.TransformerEncoder(
                dec_layer, num_layers=num_decoder_layers, norm=nn.LayerNorm(decoder_embed_dim)
            )

            patch = default_patch_sizes[m]
            ph, pw = patch if isinstance(patch, tuple) else (patch, patch)
            patch_area = ph * pw
            self.pred_heads[m] = nn.Sequential(
                nn.LayerNorm(decoder_embed_dim),
                nn.Linear(decoder_embed_dim, patch_area),
            )

        # 3D关键点回归头（可选）
        self.use_pose3d_head = use_pose3d_head
        if self.use_pose3d_head:
            total_embed_dim = embed_dim * len(modalities)
            # 从cfg读取关节数，默认22
            default_joints = 22
            joints_num = default_joints
            if cfg is not None:
                ds = getattr(cfg, "DATASETS", None)
                if ds is not None:
                    joints_num = int(getattr(ds, "JOINTS_NUM", default_joints))
            self.pose3d_head = Keypoint3DHead(in_channels=total_embed_dim, num_joints=joints_num)
        else:
            self.pose3d_head = None



    def forward(self, batch: Dict[str, torch.Tensor], mask_ratio: Optional[float] = None):
        """
        Args:
            batch: dict modality -> [B,H,W] or [B,1,H,W]
        Returns:
            total_loss: scalar
            loss_dict:  loss per modality
            masks:      mask per modality (0=keep, 1=mask)
        """
        if mask_ratio is None:
            mask_ratio = self.mask_ratio

        tokens_list, slices = [], {}
        masks, ids_restores, infos = {}, {}, {}
        B = None

        # Encoding (with mask)
        for m in self.modalities:
            if m not in batch:
                continue
            x = batch[m]
            if x.dim() == 3:
                x = x.unsqueeze(1)                          # [B,1,H,W]
            elif x.dim() == 4:
                if x.shape[1] != 1:                         # [B,T,H,W]
                    raise ValueError(f"Unexpected shape: {x.shape}")
            else:
                raise ValueError(f"Unexpected shape: {x.shape}")

            B, C, H, W = x.shape
            assert C == 1, f"{m}: expected 1-channel, got C={C}"
            if B is None:
                B = x.shape[0]
            tok, mask, ids_restore, info = self.input_adapters[m](x, mask_ratio=mask_ratio)

            # Debug info: 打印每个modality的关键信息
            # if m in ['front', 'side']:  # 只关注front和side
                # print(f"[DEBUG] {m}: Input H={info['H']}, W={info['W']}")
                # print(f"[DEBUG] {m}: Fixed target H={self.input_adapters[m].target_h}, W={self.input_adapters[m].target_w}")
                # print(f"[DEBUG] {m}: Padded H={info['H_pad']}, W={info['W_pad']}")
                # print(f"[DEBUG] {m}: Fixed grid {info['num_h']}x{info['num_w']}, L={info['L']}")

            s = slice(sum(t.shape[1] for t in tokens_list),
                      sum(t.shape[1] for t in tokens_list) + tok.shape[1])
            slices[m] = s
            tokens_list.append(tok)
            masks[m], ids_restores[m], infos[m] = mask, ids_restore, info

        if not tokens_list:
            device = next(self.parameters()).device
            return torch.tensor(0., device=device), {}, {}

        x_cat = torch.cat(tokens_list, dim=1)     # [B, L_total, D]
        encoded = self.encoder(x_cat)             # [B, L_total, D]

        # Decoding & loss
        total_loss, loss_dict = 0.0, {}
        for m, s in slices.items():
            enc_m = encoded[:, s]                           # [B, L_keep_m, D]
            ids_restore = ids_restores[m]                   # [B, L_m]
            mask = masks[m]                                 # [B, L_m]
            info = infos[m]
            L_m = info["L"]

            dec_in = self.encoder_to_decoder(enc_m)         # [B, L_keep_m, Dd]
            mask_tok = self.mask_tokens[m].repeat(B, L_m - dec_in.shape[1], 1)
            x_ = torch.cat([dec_in, mask_tok], dim=1)       # [B, L_m, Dd] (unordered)
            x_full = torch.gather(x_, 1, ids_restore.unsqueeze(-1).repeat(1, 1, self.decoder_embed_dim))
            x_full = x_full + self.decoder_pos_embeds[m]

            dec_out = self.decoders[m](x_full)              # [B, L_m, Dd]
            pred = self.pred_heads[m](dec_out)              # [B, L_m, ph*pw]

            # Target
            x_in = batch[m]
            if x_in.dim() == 3:
                x_in = x_in.unsqueeze(1)                    # [B,1,H,W]
            pl, pr, pt, pb = info["pad"]
            x_pad = F.pad(x_in, (pl, pr, pt, pb), value=0)  # [B,1,H_pad,W_pad]

            hh, ww = info["num_h"], info["num_w"]
            ph, pw = info["patch_h"], info["patch_w"]

            tgt = rearrange(
                x_pad, 'b c (hh ph) (ww pw) -> b (hh ww) (ph pw c)',
                hh=hh, ww=ww, ph=ph, pw=pw
            )  # [B, L_m, ph*pw]

            if mask is not None:
                pred_mask = pred[mask.bool()]
                tgt_mask  = tgt[mask.bool()]

                loss = F.mse_loss(pred_mask, tgt_mask)
            else:
                loss = F.mse_loss(pred, tgt)

            loss_dict[m] = loss
            total_loss = total_loss + loss

        total_loss = total_loss / max(1, len(loss_dict))
        return total_loss, loss_dict, masks

    def encode_tokens(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Encode without mask; return tokens [B, L_m, D] per modality for downstream cross-attn K/V
        """
        tokens_list, slices, out = [], {}, {}
        for m in self.modalities:
            if m not in batch:
                continue
            tok, _, _, _ = self.input_adapters[m](batch[m], mask_ratio=0.0)
            s = slice(sum(t.shape[1] for t in tokens_list),
                      sum(t.shape[1] for t in tokens_list) + tok.shape[1])
            slices[m] = s
            tokens_list.append(tok)
        if not tokens_list:
            return {}
        x_cat = torch.cat(tokens_list, dim=1)
        encoded = self.encoder(x_cat)
        for m, s in slices.items():
            out[m] = encoded[:, s]
        return out

    def forward_pose3d(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        多模态编码 + 融合后，直接回归 3D 关键点。
        返回: [B, J, 3]
        """
        if self.pose3d_head is None:
            raise RuntimeError("Pose3DHead is not initialized. Pass use_pose3d_head=True when building the model.")

        tokens_dict = self.encode_tokens(batch)  # Dict[m, [B, 64, D]]

        feats = []
        for m in self.modalities:
            if m in tokens_dict:
                tok = tokens_dict[m]  # [B, 64, D]
                B, L, D = tok.shape
                feat = tok.transpose(1, 2).reshape(B, D, 8, 8)  # [B, D, 8, 8]
                feats.append(feat)
        if not feats:
            raise ValueError("No modalities found for 3D keypoint regression")

        x = torch.cat(feats, dim=1)  # [B, D*M, 8, 8]
        keypoints3d = self.pose3d_head(x)  # [B, J, 3]
        return keypoints3d

    @torch.no_grad()
    def reconstruct_full(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Visualize the full reconstruction of the input heatmaps.
        """
        self.eval()
        tokens_list, slices = [], {}
        masks, ids_restores, infos, out = {}, {}, {}, {}

        for m in self.modalities:
            if m not in batch:
                continue
            tok, mask, ids_restore, info = self.input_adapters[m](batch[m], mask_ratio=self.mask_ratio)
            s = slice(sum(t.shape[1] for t in tokens_list),
                    sum(t.shape[1] for t in tokens_list) + tok.shape[1])
            slices[m] = s
            tokens_list.append(tok)
            masks[m], ids_restores[m], infos[m] = mask, ids_restore, info

        if not tokens_list:
            return {}

        x_cat = torch.cat(tokens_list, dim=1)           # [B, L_total, D]
        encoded = self.encoder(x_cat)

        for m, s in slices.items():
            enc_m = encoded[:, s]                        # [B, L_keep_m, D]
            ids_restore = ids_restores[m]                # [B, L_m]
            mask = masks[m]                              # [B, L_m]  (0=keep, 1=mask)
            info = infos[m]
            L_m = info["L"]

            dec_in = self.encoder_to_decoder(enc_m)      # [B, L_keep_m, Dd]
            B = dec_in.shape[0]
            mask_tok = self.mask_tokens[m].repeat(B, L_m - dec_in.shape[1], 1)
            x_ = torch.cat([dec_in, mask_tok], dim=1)
            x_full = torch.gather(x_, 1, ids_restore.unsqueeze(-1).repeat(1, 1, self.decoder_embed_dim))
            x_full = x_full + self.decoder_pos_embeds[m]
            dec_out = self.decoders[m](x_full)           # [B, L_m, Dd]
            pred = self.pred_heads[m](dec_out)           # [B, L_m, ph*pw]

            x_in = batch[m]
            if x_in.dim() == 3:
                x_in = x_in.unsqueeze(1)                 # [B,1,H,W]
            pl, pr, pt, pb = info["pad"]
            hh, ww = info["num_h"], info["num_w"]
            ph, pw = info["patch_h"], info["patch_w"]

            tgt_pad = F.pad(x_in, (pl, pr, pt, pb), value=0)   # [B,1,H_pad,W_pad]
            tgt = rearrange(
                tgt_pad, 'b c (hh ph) (ww pw) -> b (hh ww) (ph pw c)',
                hh=hh, ww=ww, ph=ph, pw=pw
            )  # [B, L_m, ph*pw]


            mask_f = mask.unsqueeze(-1)                  # [B,L,1]，1=mask
            patches = pred * mask_f + tgt * (1.0 - mask_f)

            img_pad = rearrange(
                patches, 'b (hh ww) (ph pw) -> b 1 (hh ph) (ww pw)',
                hh=hh, ww=ww, ph=ph, pw=pw
            )  # [B,1,H_pad,W_pad]

            img = img_pad[:, :, pt:pt+info["H"], pl:pl+info["W"]]  # [B,1,H,W]
            out[m] = img.squeeze(1)                                # [B,H,W]

        return out



# ---------------------------------------------------
# Preserve original factory function name, no changes needed in external training scripts
# ---------------------------------------------------
def build_heatmap_mae(config: Dict, cfg=None) -> MultiModalMaskEncoder2D:
    """
    Build single-frame (2D) MultiMAE.
    Ignores temporal_patch_size and seq_len in config.
    Supports optional img_sizes/patch_sizes customization.
    """
    return MultiModalMaskEncoder2D(
        embed_dim=config.get('embed_dim', 512),
        decoder_embed_dim=config.get('decoder_embed_dim', 512),
        num_heads=config.get('num_heads', 8),
        num_layers=config.get('num_layers', 6),
        num_decoder_layers=config.get('num_decoder_layers', 2),
        mlp_dim=config.get('mlp_dim', 2048),
        dropout=config.get('dropout', 0.0),
        mask_ratio=config.get('mask_ratio', 0.85),
        modalities=config.get('modalities', ['front', 'bird', 'side', 'doppler']),
        img_sizes=config.get('img_sizes', None),
        patch_sizes=config.get('patch_sizes', None),
        use_pose3d_head=config.get('use_pose3d_head', False),

        cfg=cfg,
    )
