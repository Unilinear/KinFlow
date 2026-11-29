"""PuLID v1 preprocessing and SDXL-Lightning rendering."""

from pathlib import Path

import cv2
import onnxruntime
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from facexlib.parsing import init_parsing_model
from facexlib.utils.face_restoration_helper import FaceRestoreHelper
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.constants import HF_HOME, HF_HUB_OFFLINE
from insightface.app import FaceAnalysis
from safetensors.torch import load_file
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import normalize, resize

from eva_clip import IMAGE_MEAN, IMAGE_STD, load_vision_model
from .attention_processor import AttnProcessor2_0, IDAttnProcessor2_0
from .encoders import IDEncoder
from .utils import img2tensor

SDXL_BASE = 'stabilityai/stable-diffusion-xl-base-1.0'
SDXL_LIGHTNING = 'ByteDance/SDXL-Lightning'
PULID = 'guozinan/PuLID'
ANTELOPE = 'DIAMONIK7777/antelopev2'
FACEXLIB_FILES = ('detection_Resnet50_Final.pth', 'parsing_parsenet.pth', 'parsing_bisenet.pth')


class PuLIDPipeline:
    """Load the frozen portrait encoder and four-step SDXL renderer."""

    def __init__(self, *, local_files_only=False):
        self.device = 'cuda'
        local_files_only = local_files_only or HF_HUB_OFFLINE
        face_cache = Path(HF_HOME) / 'kinflow' / 'facexlib'
        if local_files_only:
            missing = [name for name in FACEXLIB_FILES if not (face_cache / name).is_file()]
            if missing:
                raise FileNotFoundError(f'Offline mode: missing facexlib weights in {face_cache}: {", ".join(missing)}')
        face_cache.mkdir(parents=True, exist_ok=True)

        config = UNet2DConditionModel.load_config(SDXL_BASE, subfolder='unet', local_files_only=local_files_only)
        unet = UNet2DConditionModel.from_config(config).to(self.device, torch.float16)
        lightning = hf_hub_download(SDXL_LIGHTNING, 'sdxl_lightning_4step_unet.safetensors',
                                    local_files_only=local_files_only)
        unet.load_state_dict(load_file(lightning, device=self.device))
        self._install_attention(unet)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            SDXL_BASE, unet=unet, torch_dtype=torch.float16, variant='fp16',
            use_safetensors=True, local_files_only=local_files_only,
        ).to(self.device)
        self.pipe.watermark = None
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config, timestep_spacing='trailing',
        )
        self.pipe.set_progress_bar_config(disable=True)

        self.id_adapter = IDEncoder().to(self.device)
        self.face_helper = FaceRestoreHelper(
            upscale_factor=1, face_size=512, crop_ratio=(1, 1), det_model='retinaface_resnet50',
            save_ext='png', device=self.device, model_rootpath=str(face_cache),
        )
        self.face_helper.face_parse = None
        self.face_helper.face_parse = init_parsing_model(
            model_name='bisenet', device=self.device, model_rootpath=str(face_cache),
        )
        self.clip_vision_model = load_vision_model(self.device, local_files_only=local_files_only)
        antelope = snapshot_download(ANTELOPE, allow_patterns='*.onnx', local_files_only=local_files_only)
        if hasattr(onnxruntime, 'preload_dlls'):
            onnxruntime.preload_dlls()
        self.app = FaceAnalysis(name=antelope, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        self._load_adapter(local_files_only)

    def _install_attention(self, unet):
        processors = {}
        for name in unet.attn_processors:
            if name.endswith('attn1.processor'):
                processors[name] = AttnProcessor2_0()
                continue
            if name.startswith('mid_block'):
                hidden_size = unet.config.block_out_channels[-1]
            elif name.startswith('up_blocks'):
                block_id = int(name.split('.')[1])
                hidden_size = unet.config.block_out_channels[-1 - block_id]
            else:
                block_id = int(name.split('.')[1])
                hidden_size = unet.config.block_out_channels[block_id]
            processors[name] = IDAttnProcessor2_0(hidden_size, unet.config.cross_attention_dim).to(unet.device)
        unet.set_attn_processor(processors)
        self.id_adapter_attn_layers = nn.ModuleList(unet.attn_processors.values())

    def _load_adapter(self, local_files_only):
        path = hf_hub_download(PULID, 'pulid_v1.bin', local_files_only=local_files_only)
        state = torch.load(path, map_location='cpu', weights_only=True)
        for name in ('id_adapter', 'id_adapter_attn_layers'):
            prefix = name + '.'
            weights = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
            module = getattr(self, name)
            module.load_state_dict(weights, strict=True)
            module.eval().requires_grad_(False)

    @torch.no_grad()
    def get_id_embedding(self, image):
        """Encode an RGB portrait as unconditional and conditional identity tokens."""
        self.face_helper.clean_all()
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        faces = self.app.get(image_bgr)
        if faces:
            face = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))[-1]
            id_ante_embedding = face.embedding
        else:
            id_ante_embedding = None

        self.face_helper.read_image(image_bgr)
        self.face_helper.get_face_landmarks_5(only_center_face=True)
        self.face_helper.align_warp_face()
        if not self.face_helper.cropped_faces:
            raise ValueError('Could not align a face. Use a clear, front-facing portrait.')
        align_face = self.face_helper.cropped_faces[0]
        if id_ante_embedding is None:
            id_ante_embedding = self.app.models['recognition'].get_feat(align_face)

        id_ante_embedding = torch.from_numpy(id_ante_embedding).to(self.device)
        if id_ante_embedding.ndim == 1:
            id_ante_embedding = id_ante_embedding.unsqueeze(0)

        rgb = (img2tensor(align_face).unsqueeze(0) / 255.0).to(self.device)
        parsing = self.face_helper.face_parse(normalize(rgb, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))[0]
        parsing = parsing.argmax(dim=1, keepdim=True)
        background = sum(parsing == i for i in (0, 16, 18, 7, 8, 9, 14, 15)).bool()
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        features = torch.where(background, torch.ones_like(rgb), gray.repeat(1, 3, 1, 1))
        features = resize(features, self.clip_vision_model.image_size, InterpolationMode.BICUBIC)
        vit, hidden = self.clip_vision_model(normalize(features, IMAGE_MEAN, IMAGE_STD))
        vit = torch.div(vit, torch.norm(vit, 2, 1, True))

        cond = torch.cat([id_ante_embedding, vit], dim=-1)
        cond_emb = self.id_adapter(cond, hidden)
        uncond_emb = self.id_adapter(torch.zeros_like(cond), [torch.zeros_like(t) for t in hidden])
        return torch.cat((uncond_emb, cond_emb), dim=0)

    def render(self, prompt, negative_prompt, embedding, *, generator, id_scale, guidance_scale, steps,
               callback_on_step_end=None):
        """Render one 1024 by 1024 portrait from PuLID identity tokens."""
        return self.pipe(
            prompt=prompt, negative_prompt=negative_prompt, num_images_per_prompt=1,
            height=1024, width=1024, num_inference_steps=steps, guidance_scale=guidance_scale,
            cross_attention_kwargs={'id_embedding': embedding, 'id_scale': id_scale},
            generator=generator, callback_on_step_end=callback_on_step_end,
        ).images[0]
