"""Fast sanity checks (no dataset needed):  python train.py --mode selftest
Checks the augmentations, the four losses, the metrics and one SimCLR training step."""
import torch

from augmentations import Augment, ALL_AUGS
from losses import compute_loss, LOSS_NAMES
from metrics import alignment, uniformity, zstd, ssl_metrics
from model import SimCLR


def run():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    x = torch.rand(64, 3, 64, 64, device=dev)   # 64 images so that p=0.2 augmentations surely fire

    # --- augmentations -------------------------------------------------------------------
    for recipe in ["none", "crop", "flip", "color", "gray", "blur", "crop,color", "crop,flip,color,gray,blur"]:
        y = Augment(recipe)(x)
        assert y.shape == x.shape, (recipe, y.shape)
        assert torch.isfinite(y).all(), recipe
        assert y.min() >= 0 and y.max() <= 1, recipe
        changed = (y - x).abs().mean().item()
        if recipe == "none":
            assert changed == 0.0
        else:
            assert changed > 0.0, f"{recipe} did not change the images"
        print(f"  augment {recipe:<28} ok  (mean abs change {changed:.3f})")
    for a in ALL_AUGS:
        Augment(a)

    # --- losses --------------------------------------------------------------------------
    d = 32
    z_good = torch.randn(32, d, device=dev)
    z_pair = z_good + 0.05 * torch.randn_like(z_good)     # views almost identical
    z_rand = torch.randn(32, d, device=dev)                # unrelated "partner" views
    for name in LOSS_NAMES:
        l_pos = compute_loss(name, z_good, z_pair, 0.2, 0.5)
        l_neg = compute_loss(name, z_good, z_rand, 0.2, 0.5)
        assert torch.isfinite(l_pos) and torch.isfinite(l_neg), name
        assert l_pos.item() < l_neg.item(), f"{name}: matched views should give a smaller loss ({l_pos.item():.3f} vs {l_neg.item():.3f})"
        print(f"  loss {name:<12} ok  (matched {l_pos.item():.3f} < random {l_neg.item():.3f})")

    # NT-Xent against a direct implementation of the formula
    z1 = torch.randn(8, 16, device=dev)
    z2 = torch.randn(8, 16, device=dev)
    zn = torch.nn.functional.normalize(torch.cat([z1, z2]), dim=1)
    s = zn @ zn.t() / 0.5
    total = 0.0
    for i in range(16):
        j = (i + 8) % 16
        denom = sum(torch.exp(s[i, k]) for k in range(16) if k != i)
        total += -torch.log(torch.exp(s[i, j]) / denom)
    direct = (total / 16).item()
    fast = compute_loss("nt_xent", z1, z2, 0.5, 0.5).item()
    assert abs(direct - fast) < 1e-4, (direct, fast)
    print(f"  nt_xent matches the formula ({fast:.4f})")

    # --- metrics -------------------------------------------------------------------------
    zc = torch.randn(200, 64, device=dev)
    assert alignment(zc, zc) < 1e-6
    u_spread = uniformity(zc)
    u_collapsed = uniformity(torch.ones(200, 64, device=dev) + 1e-3 * torch.randn(200, 64, device=dev))
    assert u_spread < u_collapsed
    assert zstd(zc)[1] > 0.5 and zstd(torch.ones(200, 64, device=dev) + 1e-4 * torch.randn(200, 64, device=dev))[1] < 0.05
    print(f"  metrics ok  (uniformity spread {u_spread:.2f} < collapsed {u_collapsed:.2f})")

    # --- one SimCLR training step --------------------------------------------------------
    model = SimCLR(1e-3, 64, 32, "nt_xent", 0.2, 0.5).to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    aug = Augment("crop,flip,color,gray,blur")
    # Same precision as the real training (16-mixed on a GPU), for every loss: this catches fp16 overflows.
    for name in LOSS_NAMES:
        losses = []
        for _ in range(3):
            with torch.autocast(device_type=torch.device(dev).type, dtype=torch.float16, enabled=(dev == "cuda")):
                z = model.projector(model.encoder(torch.cat([aug(x), aug(x)])))
                loss = compute_loss(name, *z.chunk(2), 0.2, 0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert all(l == l and abs(l) < 1e6 for l in losses), (name, losses)
        print(f"  SimCLR steps ok with {name:<12} (loss {losses[0]:.3f} -> {losses[-1]:.3f}, autocast={dev == 'cuda'})")
    # Reproduce the real situation after trainer.fit: model on the CPU, then only the encoder moved to the GPU.
    model.cpu()
    if dev == "cuda":
        model.encoder.to(dev)
    m = ssl_metrics(model, (x.cpu() * 255).byte(), aug, batch_size=8)
    print("  ssl_metrics ok:", {k: round(v, 4) for k, v in m.items()})
    print("SELFTEST OK")
