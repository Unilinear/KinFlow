"""Parent-to-child portrait synthesis with KinFlow and PuLID."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import torch
from huggingface_hub.constants import HF_HUB_OFFLINE
from safetensors.torch import load_file

from pulid import attention_processor as attention
from pulid.pipeline import PuLIDPipeline
from pulid.utils import resize_numpy_image_long

from .model import KinshipFlowNet, sample_child_embeddings

RELEASE_URL = 'https://github.com/Unilinear/KinFlow/releases/download/v1.0.0'
WEIGHTS = {
    'fp16': '5a6f2ba0626800c99f5aedaf72c476eb807d53c5ca7cb8ca85e6659cb836511c',
    'fp32': 'f44a62fc44996837cc8f7b0dc478c9d58e19072ddbe2e32fa1632c76b1c3ff4a',
}
NEGATIVE_PROMPT = (
    'flaws in the eyes, flaws in the face, flaws, lowres, non-HDRi, low quality, '
    'worst quality, artifacts noise, text, watermark, glitch, deformed, mutated, '
    'ugly, disfigured, hands, low resolution, partially rendered objects, '
    'deformed or partially rendered eyes, deformed eyeballs, cross-eyed, blurry'
)


def download_checkpoint(precision='fp16', directory='weights', *, local_files_only=False):
    """Resolve and verify a KinFlow release asset, downloading it if needed."""
    expected = WEIGHTS[precision]
    path = Path(directory) / f'kinflow_{precision}.safetensors'
    if path.is_file():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch for {path}. Remove it or pass --checkpoint.')
        return path
    if local_files_only or HF_HUB_OFFLINE:
        raise FileNotFoundError(f'Offline mode: {path} is missing. Pass --checkpoint with a local file.')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    sha = hashlib.sha256()
    try:
        with urlopen(f'{RELEASE_URL}/{path.name}', timeout=60) as response:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                tmp = Path(handle.name)
                while chunk := response.read(1024 * 1024):
                    sha.update(chunk)
                    handle.write(chunk)
        if sha.hexdigest() != expected:
            raise ValueError(f'Checksum mismatch for downloaded {path.name}.')
        tmp.replace(path)
    except URLError as exc:
        raise RuntimeError(f'Could not download {path.name}; use --checkpoint with a local file.') from exc
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def load_flow_model(checkpoint, device='cuda'):
    """Load a pure tensor checkpoint, keeping the ODE model in FP32."""
    path = Path(checkpoint).expanduser()
    if path.suffix == '.safetensors':
        state = load_file(str(path), device='cpu')
    elif path.suffix == '.pt':
        state = torch.load(path, map_location='cpu', weights_only=True)
    else:
        raise ValueError('Expected a .safetensors or .pt state dictionary.')
    net = KinshipFlowNet().float()
    net.load_state_dict(state, strict=True)
    return net.to(device).eval().requires_grad_(False)


class KinFlowPipeline:
    """Encode two parent portraits, sample child identities, and render them."""

    def __init__(self, checkpoint=None, *, local_files_only=False):
        if not torch.cuda.is_available():
            raise RuntimeError('KinFlow requires a CUDA-capable PyTorch installation and NVIDIA GPU.')
        if checkpoint is None:
            checkpoint = download_checkpoint(local_files_only=local_files_only)
        self.device = 'cuda'
        self.flow = load_flow_model(checkpoint, device=self.device)
        attention.NUM_ZERO = 8
        attention.ORTHO = False
        attention.ORTHO_v2 = True
        self.renderer = PuLIDPipeline(local_files_only=local_files_only)

    @torch.no_grad()
    def encode_parents(self, father, mother):
        """Read and encode both portraits; reuse the result for multiple siblings."""
        parents = []
        for path in (father, mother):
            bgr = cv2.imread(str(Path(path).expanduser()))
            if bgr is None:
                raise FileNotFoundError(f'Could not read portrait: {path}')
            rgb = resize_numpy_image_long(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            try:
                parents.append(self.renderer.get_id_embedding(rgb).float())
            except ValueError as exc:
                raise ValueError(f'{path}: {exc}') from exc
        return torch.stack(parents)

    @torch.no_grad()
    def sample(self, parents, *, flow_seed, sigma=0.75, cfg_scale=0.85, flow_steps=4):
        """Draw a child identity with a dedicated seed for ODE noise."""
        father, mother = parents[:, 1].unsqueeze(1)
        generator = torch.Generator(device=self.device).manual_seed(flow_seed)
        cond = sample_child_embeddings(self.flow, father, mother, generator=generator,
                                       steps=flow_steps, sigma=sigma, cfg_scale=cfg_scale)[0]
        return torch.stack((parents[0, 0], cond))

    @torch.no_grad()
    def render(self, embedding, prompt, *, render_seed, id_scale=1.2, sdxl_cfg=1.0, sdxl_steps=4,
               callback_on_step_end=None):
        """Render the child identity with an independent SDXL seed."""
        generator = torch.Generator(device=self.device).manual_seed(render_seed)
        return self.renderer.render(prompt, NEGATIVE_PROMPT, embedding, generator=generator,
                                    id_scale=id_scale, guidance_scale=sdxl_cfg, steps=sdxl_steps,
                                    callback_on_step_end=callback_on_step_end)
