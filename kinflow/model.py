"""Conditional kinship flow in PuLID identity-embedding space."""

import math

import torch
from torch import nn

EMB_TOKENS = 10
EMB_TOKEN_DIM = 2048
ROLES = ('father', 'mother', 'child')


class KinshipFlowNet(nn.Module):
    """Predict a family member's identity from two role-labeled embeddings."""

    def __init__(self, d_model=512, nhead=8, num_layers=2, dim_ff=1024):
        super().__init__()
        self.d_model = d_model
        self.cond_proj = nn.Sequential(nn.Linear(EMB_TOKEN_DIM, d_model), nn.LayerNorm(d_model))
        self.state_proj = nn.Sequential(nn.Linear(EMB_TOKEN_DIM, d_model), nn.LayerNorm(d_model))
        self.role_embs = nn.ParameterDict({
            role: nn.Parameter(torch.randn(1, 1, d_model) * 0.02) for role in ROLES
        })
        self.pos_emb = nn.Parameter(torch.randn(1, EMB_TOKENS, d_model) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=0.1, activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.vel_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, EMB_TOKEN_DIM))

    def _sinusoidal_embedding(self, t, device):
        half = self.d_model // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device).float() / half)
        args = torch.tensor([t], device=device).float() * freqs
        return torch.cat([args.cos(), args.sin()]).unsqueeze(0)

    def _velocity(self, x, t, cond, role_out):
        state = self.state_proj(x) + self.pos_emb + self.role_embs[role_out]
        tokens = torch.cat([cond, state], dim=1)
        t_emb = self.time_mlp(self._sinusoidal_embedding(t, x.device))
        tokens = self.transformer(tokens + t_emb.unsqueeze(1))
        return self.vel_proj(tokens[:, 20:, :])

    def forward(self, emb_a, emb_b, role_a='father', role_b='mother', role_out='child',
                num_steps=4, noise_scale=0.0, eps=None):
        """Integrate from the noisy mean of two (B, 10, 2048) embeddings."""
        if num_steps < 1:
            raise ValueError('The number of flow steps must be positive.')
        a = self.cond_proj(emb_a) + self.pos_emb + self.role_embs[role_a]
        b = self.cond_proj(emb_b) + self.pos_emb + self.role_embs[role_b]
        cond = torch.cat([a, b], dim=1)
        x = 0.5 * emb_a + 0.5 * emb_b
        if noise_scale > 0:
            if eps is None:
                eps = torch.randn_like(x)
            x = x + noise_scale * eps
        dt = 1.0 / num_steps
        for i in range(num_steps):
            x = x + self._velocity(x, i * dt, cond, role_out) * dt
        return x


def cfg_predict(net, father, mother, eps, *, steps=4, sigma=0.75, cfg_scale=0.85):
    """Blend unconditional and family-conditioned flows using shared noise."""
    zeros = torch.zeros_like(father)
    uncond = net(zeros, zeros, num_steps=steps, noise_scale=sigma, eps=eps)
    cond = net(father, mother, num_steps=steps, noise_scale=sigma, eps=eps)
    return uncond + cfg_scale * (cond - uncond)


@torch.no_grad()
def sample_child_embeddings(net, father, mother, *, generator, steps=4, sigma=0.75, cfg_scale=0.85):
    """Sample one child embedding per pair of batched FP32 parent embeddings."""
    eps = torch.randn(father.shape, device=father.device, dtype=father.dtype, generator=generator)
    return cfg_predict(net, father, mother, eps, steps=steps, sigma=sigma, cfg_scale=cfg_scale)
