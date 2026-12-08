# eval_knn.py - weighted k-NN on L2-normalised representations (k=20, cosine, temperature 0.07)

import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_features(encoder, dataloader, device):
    """Pass all images through the frozen encoder; return L2-normalised features and labels."""
    encoder.eval()
    encoder.to(device)
    features, labels = [], []
    for x, y in dataloader:
        x = x.to(device)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        h = encoder(x)
        h = F.normalize(h, p=2, dim=1)
        features.append(h.cpu())
        labels.append(y)
    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def evaluate_knn(encoder, train_loader, val_loader, num_classes=200, k=20, temperature=0.07, device="cuda"):
    """Cosine-similarity weighted k-NN accuracy (k=20): vote weight exp(sim / temperature)."""
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    train_h, train_y = extract_features(encoder, train_loader, device)
    val_h, val_y = extract_features(encoder, val_loader, device)

    correct = 0
    total = val_h.size(0)
    train_h_t = train_h.t().to(device)
    train_y = train_y.to(device)

    chunk_size = 512
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        query = val_h[start:end].to(device)
        sim = torch.mm(query, train_h_t)

        topk_sim, topk_idx = sim.topk(k, dim=1, largest=True, sorted=True)
        topk_labels = train_y[topk_idx]

        weights = torch.exp(topk_sim / temperature)
        one_hot = F.one_hot(topk_labels, num_classes=num_classes).float()
        votes = (one_hot * weights.unsqueeze(-1)).sum(dim=1)

        preds = votes.argmax(dim=1).cpu()
        correct += (preds == val_y[start:end]).sum().item()

    return correct / total
