"""Two-dimensional rotary position encoding adapted from EVA-CLIP."""

import torch
from einops import rearrange, repeat
from torch import nn


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim, pt_seq_len, ft_seq_len):
        super().__init__()
        freqs = 1. / (10000 ** (torch.arange(0, dim, 2)[:dim // 2].float() / dim))
        t = torch.arange(ft_seq_len) / ft_seq_len * pt_seq_len
        freqs = torch.einsum('..., f -> ... f', t, freqs)
        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
        width = freqs.shape[-1]
        freqs = torch.cat((
            freqs[:, None, :].expand(-1, ft_seq_len, -1),
            freqs[None, :, :].expand(ft_seq_len, -1, -1),
        ), dim=-1)
        self.register_buffer('freqs_cos', freqs.cos().view(-1, 2 * width), persistent=False)
        self.register_buffer('freqs_sin', freqs.sin().view(-1, 2 * width), persistent=False)

    def forward(self, t):
        pairs = rearrange(t, '... (d r) -> ... d r', r=2)
        x1, x2 = pairs.unbind(dim=-1)
        rotated = rearrange(torch.stack((-x2, x1), dim=-1), '... d r -> ... (d r)')
        return t * self.freqs_cos + rotated * self.freqs_sin
