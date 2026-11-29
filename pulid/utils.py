"""Image conversion for PuLID face preprocessing."""

import cv2
import torch


def resize_numpy_image_long(image, long_edge=1024):
    """Downsize an image to at most long_edge pixels on its longest side."""
    h, w = image.shape[:2]
    if max(h, w) <= long_edge:
        return image
    scale = long_edge / max(h, w)
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LANCZOS4)


def img2tensor(image):
    """Convert a BGR image to an RGB tensor, retaining the original range."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.transpose(2, 0, 1)).float()
