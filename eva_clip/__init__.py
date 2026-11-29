"""The EVA02-CLIP vision tower used by PuLID."""

import torch
from huggingface_hub import hf_hub_download

from .eva_vit_model import EVAVisionTransformer

IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def load_vision_model(device, *, local_files_only=False):
    """Load the frozen vision tower, without the unused text encoder."""
    path = hf_hub_download('QuanSun/EVA-CLIP', 'EVA02_CLIP_L_336_psz14_s6B.pt',
                           local_files_only=local_files_only)
    weights = torch.load(path, weights_only=True, map_location='cpu')
    for key in ('model', 'module', 'state_dict'):
        if key in weights:
            weights = weights[key]
            break
    vision = {}
    for name, tensor in weights.items():
        name = name.removeprefix('module.')
        if name.startswith('visual.') and not name.endswith(('freqs_cos', 'freqs_sin')):
            vision[name.removeprefix('visual.')] = tensor
    model = EVAVisionTransformer()
    model.load_state_dict(vision, strict=True)
    return model.to(device).eval().requires_grad_(False)
