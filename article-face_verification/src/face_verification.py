import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import roc_curve, auc


# 1) Dataset: LFW Triplets (Anchor, Positive, Negative)

class LFWTriplet(Dataset):
    """
    Dataset wrapper for LFW that generates triplets:
    Anchor, Positive (same person), Negative (different person).
    """
    def __init__(self, resize=0.5, color=True):
        data = fetch_lfw_people(resize=resize, color=color, funneled=True)
        self.images = data.images.astype(np.float32)
        self.targets = data.target
        self.names = data.target_names

        # Normalize and reshape
        if not color:
            self.images = self.images[:, None, :, :] / 255.0
        else:
            self.images = np.transpose(self.images, (0, 3, 1, 2)) / 255.0

        # Index map for sampling positives/negatives
        self.class_to_indices = {}
        for idx, label in enumerate(self.targets):
            self.class_to_indices.setdefault(label, []).append(idx)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        anchor_img = torch.from_numpy(self.images[idx])
        anchor_label = self.targets[idx]

        # Select a positive sample (same person)
        pos_idx = random.choice(self.class_to_indices[anchor_label])
        positive_img = torch.from_numpy(self.images[pos_idx])

        # Select a negative sample (different person)
        neg_label = random.choice([l for l in self.class_to_indices.keys() if l != anchor_label])
        neg_idx = random.choice(self.class_to_indices[neg_label])
        negative_img = torch.from_numpy(self.images[neg_idx])

        return anchor_img, positive_img, negative_img


# 2) Model: ResNet-18 Embedding

class ResNetEmbedding(nn.Module):
    """
    ResNet-18 backbone modified for face embeddings.
    Outputs a normalized 128-D vector for each input face.
    """
    def __init__(self, out_dim=128, in_ch=3):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        if in_ch == 1:
            base.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        base.fc = nn.Identity()
        self.base = base
        self.fc = nn.Linear(512, out_dim)

    def forward(self, x):
        x = self.base(x)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)


# 3) Loss: Triplet Loss

class TripletLoss(nn.Module):
    """
    Triplet loss: enforces anchor-positive pairs closer
    than anchor-negative pairs by a margin.
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos_dist = torch.norm(anchor - positive, dim=1)
        neg_dist = torch.norm(anchor - negative, dim=1)
        losses = F.relu(pos_dist - neg_dist + self.margin)
        return losses.mean()


# 4) Training / Evaluation Utilities

def train_epoch(model, loader, optimizer, criterion, device):
    """
    Train the model for one epoch.
    """
    model.train()
    running_loss = 0.0
    for a, p, n in loader:
        a, p, n = a.to(device), p.to(device), n.to(device)
        optimizer.zero_grad()
        za, zp, zn = model(a), model(p), model(n)
        loss = criterion(za, zp, zn)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * a.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    """
    Evaluate model using ROC-AUC and Equal Error Rate (EER).
    """
    model.eval()
    sims, labels = [], []
    for a, p, n in loader:
        a, p, n = a.to(device), p.to(device), n.to(device)
        za, zp, zn = model(a), model(p), model(n)

        # Positive pairs (same person)
        sims.extend(F.cosine_similarity(za, zp).cpu().numpy())
        labels.extend([1] * len(za))

        # Negative pairs (different person)
        sims.extend(F.cosine_similarity(za, zn).cpu().numpy())
        labels.extend([0] * len(za))

    sims = np.array(sims)
    labels = np.array(labels)

    fpr, tpr, thresh = roc_curve(labels, sims)
    roc_auc = auc(fpr, tpr)

    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    thr = thresh[idx]
    return float(roc_auc), float(eer), float(thr)


def plot_losses(train_losses, title="Training Loss"):
    """
    Plot training loss curve.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True)
    plt.show()


# 5) Main Training Loop

def main(epochs=5, batch_size=64, lr=1e-3, resize=0.5, color=True, margin=1.0, out_file="resnet_triplet.pth"):
    """
    Main training pipeline for ResNet-based Face Verification.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset & Loader
    train_ds = LFWTriplet(resize=resize, color=color)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    in_ch = 3 if color else 1
    model = ResNetEmbedding(in_ch=in_ch).to(device)
    criterion = TripletLoss(margin=margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_auc, best_thr = 0.0, None
    train_losses = []

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        auc_val, eer, thr = evaluate(model, train_loader, device)

        train_losses.append(train_loss)

        print(f"Epoch {epoch:02d} | Loss {train_loss:.4f} | AUC {auc_val:.4f} | EER {eer:.4f} | Thr {thr:.3f}")

        if auc_val > best_auc:
            best_auc, best_thr = auc_val, thr
            torch.save({
                "model": model.state_dict(),
                "in_ch": in_ch,
                "thr": thr
            }, out_file)

    print(f"Best model saved to {out_file} with AUC={best_auc:.4f}, Thr={best_thr:.3f}")
    plot_losses(train_losses)


if __name__ == "__main__":
    main()
