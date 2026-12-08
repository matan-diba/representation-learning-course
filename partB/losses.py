"""Contrastive losses for SimCLR. z1[i] and z2[i] are the two views of image i.

All losses stack the two views into one matrix of 2N vectors, L2-normalise them so that the
dot product is the cosine similarity s_ik, and treat the partner view as the positive and the
other 2N-2 views as negatives N(i).
"""
import torch
import torch.nn.functional as F


def _setup(z1, z2):
    z = F.normalize(torch.cat([z1, z2], dim=0).float(), dim=-1)   # [2N, D] (float32 even under AMP)
    n = z.shape[0]
    half = n // 2
    idx = torch.arange(n, device=z.device)
    pos_idx = (idx + half) % n                                    # index of the partner view
    sim = z @ z.t()                                               # cosine similarity, [2N, 2N]
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    pos_mask = torch.zeros(n, n, dtype=torch.bool, device=z.device)
    pos_mask[idx, pos_idx] = True
    neg_mask = ~(self_mask | pos_mask)
    return sim, idx, pos_idx, self_mask, neg_mask


def nt_xent_loss(z1, z2, temperature):
    """NT-Xent: -log( exp(s_ij/t) / sum_{k != i} exp(s_ik/t) ), averaged over the 2N anchors."""
    sim, idx, pos_idx, self_mask, _ = _setup(z1, z2)
    logits = (sim / temperature).masked_fill(self_mask, -1e9)
    return F.cross_entropy(logits, pos_idx)


def nt_logistic_loss(z1, z2, temperature):
    """NT-Logistic: -log sigmoid(s_ij/t) - mean_{k in N(i)} log sigmoid(-s_ik/t)."""
    sim, idx, pos_idx, _, neg_mask = _setup(z1, z2)
    logits = sim / temperature
    pos_term = -F.logsigmoid(logits[idx, pos_idx])
    neg_term = -(F.logsigmoid(-logits) * neg_mask).sum(dim=1) / neg_mask.sum(dim=1)
    return (pos_term + neg_term).mean()


def dcl_loss(z1, z2, temperature):
    """Decoupled contrastive loss: -s_ij/t + log sum_{k in N(i)} exp(s_ik/t)."""
    sim, idx, pos_idx, _, neg_mask = _setup(z1, z2)
    logits = sim / temperature
    neg_logits = logits.masked_fill(~neg_mask, -1e9)
    return (-logits[idx, pos_idx] + torch.logsumexp(neg_logits, dim=1)).mean()


def triplet_loss(z1, z2, margin):
    """Margin triplet: mean_{k in N(i)} max(0, s_ik - s_ij + m)."""
    sim, idx, pos_idx, _, neg_mask = _setup(z1, z2)
    pos = sim[idx, pos_idx].unsqueeze(1)
    loss = F.relu(sim - pos + margin) * neg_mask
    return (loss.sum(dim=1) / neg_mask.sum(dim=1)).mean()


LOSS_NAMES = ("nt_xent", "nt_logistic", "dcl", "triplet")


def compute_loss(name, z1, z2, temperature, margin):
    if name not in LOSS_NAMES:
        raise ValueError(f"unknown loss {name!r}; choose from {LOSS_NAMES}")
    # Always compute the loss in float32: under mixed precision (16-mixed) the matmul would
    # otherwise be done in fp16, where the -1e9 mask value overflows.
    with torch.autocast(device_type=z1.device.type, enabled=False):
        z1, z2 = z1.float(), z2.float()
        if name == "nt_xent":
            return nt_xent_loss(z1, z2, temperature)
        if name == "nt_logistic":
            return nt_logistic_loss(z1, z2, temperature)
        if name == "dcl":
            return dcl_loss(z1, z2, temperature)
        return triplet_loss(z1, z2, margin)
