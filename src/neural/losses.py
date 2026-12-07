"""Loss functions for CUT: LSGAN Adversarial Loss and PatchNCE Contrastive Loss.

PatchNCE (Park et al., ECCV 2020) maximizes mutual information between
corresponding spatial patches of the input portrait X and output pixel art G(X)
using InfoNCE cross-entropy over L2-normalized projected patch embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSGANLoss(nn.Module):
    """Least-Squares GAN loss (more stable gradients than vanilla BCE GAN loss)."""

    def __init__(self) -> None:
        super().__init__()
        self.loss = nn.MSELoss()

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target_val = 1.0 if target_is_real else 0.0
        target = torch.full_like(prediction, fill_value=target_val)
        return self.loss(prediction, target)


class PatchSampleMLP(nn.Module):
    """2-layer projection head per encoder scale that samples & normalizes patch features."""

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.mlps = nn.ModuleList()
        self.initialized = False

    def create_mlp(self, feats: list[torch.Tensor]) -> None:
        """Lazily build one 2-layer MLP per hooked encoder feature map."""
        device = feats[0].device
        for feat in feats:
            in_ch = feat.shape[1]
            mlp = nn.Sequential(
                nn.Linear(in_ch, self.embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.embed_dim, self.embed_dim),
            ).to(device)
            self.mlps.append(mlp)
        self.initialized = True

    def forward(
        self,
        feats: list[torch.Tensor],
        num_patches: int = 256,
        patch_ids: list[torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if not self.initialized:
            self.create_mlp(feats)

        projected_feats: list[torch.Tensor] = []
        sampled_ids: list[torch.Tensor] = []

        for idx, feat in enumerate(feats):
            # (B, C, H, W) -> (B, H*W, C)
            b, c, h, w = feat.shape
            flat = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)

            if patch_ids is not None:
                ids = patch_ids[idx]
            else:
                n_loc = h * w
                n_sample = min(num_patches, n_loc)
                ids = torch.randperm(n_loc, device=feat.device)[:n_sample]

            sampled = flat[:, ids, :]              # (B, S, C)
            sampled = sampled.reshape(-1, c)       # (B*S, C)
            proj = self.mlps[idx](sampled)         # (B*S, embed_dim)
            proj = F.normalize(proj, p=2, dim=-1)  # Unit hypersphere for cosine similarity

            projected_feats.append(proj)
            sampled_ids.append(ids)

        return projected_feats, sampled_ids


class PatchNCELoss(nn.Module):
    """InfoNCE contrastive loss between query patches (output) and key patches (input)."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(
        self,
        feat_q: torch.Tensor,
        feat_k: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Compute InfoNCE loss for one feature scale.

        Args:
            feat_q: Projected output patches of shape (B*S, D), L2-normalized.
            feat_k: Projected input patches of shape (B*S, D), L2-normalized (detached).
            batch_size: Mini-batch size B.
        """
        num_patches = feat_q.shape[0] // batch_size
        dim = feat_q.shape[1]

        # Detach keys so contrastive gradients flow through the generated image branch
        q = feat_q.view(batch_size, num_patches, dim)
        k = feat_k.detach().view(batch_size, num_patches, dim)

        # Positive logit: cosine similarity between matching (b, s) query & key -> (B, S, 1)
        l_pos = torch.bmm(q.reshape(-1, 1, dim), k.reshape(-1, dim, 1)).view(batch_size, num_patches, 1)

        # Negative logits: cosine similarity against all other patches in the same image -> (B, S, S)
        l_neg = torch.bmm(q, k.transpose(2, 1))

        # Mask out the diagonal (self-match) from negatives
        diag_mask = torch.eye(num_patches, dtype=torch.bool, device=q.device).unsqueeze(0)
        l_neg.masked_fill_(diag_mask, -1e4)

        # Concatenate positive at index 0 -> (B*S, 1 + S)
        logits = torch.cat([l_pos, l_neg], dim=2).view(batch_size * num_patches, -1)
        logits = logits / self.temperature

        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=q.device)
        return self.cross_entropy(logits, labels)
