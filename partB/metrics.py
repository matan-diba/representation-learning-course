"""Representation-quality checks for the contrastive models (all on the validation set)."""
import math
import torch
import torch.nn.functional as F


def alignment(z1, z2):
    """E ||z1_hat - z2_hat||^2 over positive pairs (lower = positives closer)."""
    return (F.normalize(z1, dim=1) - F.normalize(z2, dim=1)).pow(2).sum(dim=1).mean().item()


def uniformity(z, t=2.0):
    """log E exp(-t ||z_i_hat - z_j_hat||^2) over all pairs (lower = more uniform on the sphere)."""
    z = F.normalize(z, dim=1)
    return torch.pdist(z, p=2).pow(2).mul(-t).exp().mean().log().item()


def zstd(z):
    """Mean per-dimension std of z_hat, and the same times sqrt(D).
    Isotropic points on the sphere give std ~ 1/sqrt(D) per dimension, i.e. the scaled value ~ 1.
    A value near 0 means the representation collapsed."""
    z = F.normalize(z, dim=1)
    s = z.std(dim=0).mean().item()
    return s, s * math.sqrt(z.shape[1])


@torch.no_grad()
def ssl_metrics(model, images_u8, augment, batch_size=500):
    """alignment from two augmented views, uniformity and std from the clean images."""
    # After trainer.fit Lightning moves the model back to the CPU and evaluate_knn only moves the encoder
    # to the GPU, so put the WHOLE model (encoder + projector) on one device explicitly.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    z_clean, a_vals = [], []
    for start in range(0, images_u8.shape[0], batch_size):
        x = images_u8[start:start + batch_size].to(device).float() / 255.0
        v1, v2 = augment(x), augment(x)
        zp1 = model.project(v1)
        zp2 = model.project(v2)
        a_vals.append(alignment(zp1.float(), zp2.float()) * x.shape[0])
        z_clean.append(model.project(x).float())
    z_clean = torch.cat(z_clean, dim=0)
    s, s_scaled = zstd(z_clean)
    return {
        "alignment": sum(a_vals) / images_u8.shape[0],
        "uniformity": uniformity(z_clean),
        "z_std": s,
        "z_std_scaled": s_scaled,
    }
