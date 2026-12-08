"""Batched GPU augmentations for SimCLR (pure PyTorch, no per-image Python loop).

Every function takes a float tensor x in [0, 1] of shape [B, 3, H, W] and draws
independent random parameters for each image in the batch.

The pool that we ablate (B2) has five augmentations:
    crop  - random resized crop (scale 0.2-1, aspect 3/4-4/3), resampled back to the input size
    flip  - random horizontal flip (p = 0.5)
    color - colour jitter: brightness/contrast/saturation 0.8, hue 0.2, applied with p = 0.8
    gray  - random grayscale (p = 0.2)
    blur  - gaussian blur, kernel 7, sigma in [0.1, 2], applied with p = 0.5
The SimCLR default recipe uses all five. "none" disables augmentation.
"""
import math
import torch
import torch.nn.functional as F

ALL_AUGS = ("crop", "flip", "color", "gray", "blur")

# RGB <-> YIQ, used for the hue rotation
_T = torch.tensor([[0.299, 0.587, 0.114],
                   [0.596, -0.274, -0.322],
                   [0.211, -0.523, 0.312]])
_T_INV = torch.linalg.inv(_T)


def parse_recipe(text):
    """'crop,color' -> ('crop', 'color'). 'none' or '' -> ()."""
    if text is None:
        return ()
    names = tuple(n.strip() for n in str(text).replace("+", ",").split(",") if n.strip())
    if names == ("none",):
        return ()
    for n in names:
        if n not in ALL_AUGS:
            raise ValueError(f"unknown augmentation {n!r}; choose from {ALL_AUGS} or 'none'")
    return names


def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def crop_and_flip(x, do_crop, do_flip, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3)):
    """Random resized crop and/or horizontal flip, done with one affine grid_sample."""
    if not (do_crop or do_flip):
        return x
    B = x.shape[0]
    dev = x.device
    if do_crop:
        area = torch.empty(B, device=dev).uniform_(scale[0], scale[1])
        log_r = torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1]))
        r = torch.exp(log_r)
        w = torch.sqrt(area * r).clamp(max=1.0)       # crop width  as a fraction of the image
        h = torch.sqrt(area / r).clamp(max=1.0)       # crop height as a fraction of the image
        cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)   # crop centre, normalised coords
        cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    else:
        w = torch.ones(B, device=dev)
        h = torch.ones(B, device=dev)
        cx = torch.zeros(B, device=dev)
        cy = torch.zeros(B, device=dev)
    if do_flip:
        sign = torch.where(torch.rand(B, device=dev) < 0.5, -torch.ones(B, device=dev), torch.ones(B, device=dev))
    else:
        sign = torch.ones(B, device=dev)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = w * sign
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def color_jitter(x, brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2, p=0.8):
    B = x.shape[0]
    dev = x.device
    y = x
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - brightness, 1 + brightness)
    y = (y * b).clamp(0, 1)
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - contrast, 1 + contrast)
    mean = _gray(y).mean(dim=(1, 2, 3), keepdim=True)
    y = ((y - mean) * c + mean).clamp(0, 1)
    s = torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - saturation, 1 + saturation)
    g = _gray(y)
    y = ((y - g) * s + g).clamp(0, 1)
    angle = torch.empty(B, device=dev).uniform_(-hue, hue) * 2 * math.pi
    cos, sin = torch.cos(angle), torch.sin(angle)
    R = torch.zeros(B, 3, 3, device=dev)
    R[:, 0, 0] = 1
    R[:, 1, 1] = cos
    R[:, 1, 2] = -sin
    R[:, 2, 1] = sin
    R[:, 2, 2] = cos
    M = _T_INV.to(dev) @ R @ _T.to(dev)               # [B, 3, 3]
    y = torch.einsum("bij,bjhw->bihw", M, y).clamp(0, 1)
    apply = torch.rand(B, 1, 1, 1, device=dev) < p
    return torch.where(apply, y, x)


def random_gray(x, p=0.2):
    B = x.shape[0]
    g = _gray(x).expand(-1, 3, -1, -1)
    apply = torch.rand(B, 1, 1, 1, device=x.device) < p
    return torch.where(apply, g, x)


def gaussian_blur(x, p=0.5, kernel=7, sigma=(0.1, 2.0)):
    B, C, H, W = x.shape
    dev = x.device
    r = kernel // 2
    sig = torch.empty(B, device=dev).uniform_(sigma[0], sigma[1])
    ax = torch.arange(-r, r + 1, device=dev, dtype=x.dtype)
    ker = torch.exp(-(ax[None, :] ** 2) / (2 * sig[:, None] ** 2))
    ker = ker / ker.sum(dim=1, keepdim=True)          # [B, k]
    ker = ker.repeat_interleave(C, dim=0)             # [B*C, k]: sample-major, matches the reshape below
    xr = x.reshape(1, B * C, H, W)
    xr = F.pad(xr, (r, r, 0, 0), mode="reflect")
    xr = F.conv2d(xr, ker.view(B * C, 1, 1, kernel), groups=B * C)
    xr = F.pad(xr, (0, 0, r, r), mode="reflect")
    xr = F.conv2d(xr, ker.view(B * C, 1, kernel, 1), groups=B * C)
    y = xr.reshape(B, C, H, W)
    apply = torch.rand(B, 1, 1, 1, device=dev) < p
    return torch.where(apply, y, x)


class Augment:
    """Callable recipe. Usage: aug = Augment('crop,color'); view = aug(x)."""

    def __init__(self, recipe):
        self.names = parse_recipe(recipe)

    def __call__(self, x):
        if not self.names:
            return x
        # fp32 on purpose: no autocast, so grid_sample / conv keep full precision whatever the trainer does
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            x = crop_and_flip(x, "crop" in self.names, "flip" in self.names)
            if "color" in self.names:
                x = color_jitter(x)
            if "gray" in self.names:
                x = random_gray(x)
            if "blur" in self.names:
                x = gaussian_blur(x)
            return x.clamp(0, 1)

    def __repr__(self):
        return "Augment(" + (",".join(self.names) or "none") + ")"
