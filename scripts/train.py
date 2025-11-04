"""Train TorchShuffleNet to mimic a target shuffler using a pairwise ranking loss.

This script trains the PyTorch ShuffleNet to reproduce permutations sampled
from a target (here: Python's random shuffle). The loss is a pairwise hinge
loss comparing model score differences to the target pairwise order. The
fitness metric is the fraction of correctly-ordered pairs (higher is better).

Usage (quick):
  PYTHONPATH=/workspaces/codespaces-blank python3 scripts/train.py --epochs 3 --iterations 50 --deck-size 16

Defaults keep runs small; increase `deck-size` to 52 to train on a full deck.
"""
from __future__ import annotations

import argparse
import random
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from shuffle_nn.torch_model import TorchShuffleNet


def sample_target_permutation(batch: int, deck_size: int, rng: random.Random) -> torch.Tensor:
    """Return a tensor of shape (batch, deck_size) with permutations (indices).
    Each row is a permutation of [0..deck_size-1].
    """
    perms = []
    for _ in range(batch):
        arr = list(range(deck_size))
        rng.shuffle(arr)
        perms.append(arr)
    return torch.tensor(perms, dtype=torch.long)


def pairwise_order_from_perm(perm: torch.Tensor) -> torch.Tensor:
    """Given perm (batch, n) return pairwise order matrix (batch, n, n)

    order[b,i,j] = 1 if card i comes before card j in the perm, else 0
    """
    # compute position of each card
    # perm is indices; to get position per card, we invert permutation
    batch, n = perm.shape
    pos = torch.empty_like(perm)
    # pos[b, card] = position index
    for b in range(batch):
        pos[b, perm[b]] = torch.arange(n, device=perm.device)

    # compare positions
    # pos_i < pos_j -> True if i before j
    order = (pos.unsqueeze(2) < pos.unsqueeze(1)).float()
    return order


def pairwise_hinge_loss(scores: torch.Tensor, order: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """Hinge loss over pairwise comparisons.

    scores: (batch, n)
    order: (batch, n, n) with 1.0 if i before j else 0.0
    y in {1, -1} where y=1 means i before j
    loss = mean(max(0, margin - y * (s_i - s_j))) over i != j
    """
    batch, n = scores.shape
    # pairwise score differences s_i - s_j -> (batch, n, n)
    s_i = scores.unsqueeze(2)
    s_j = scores.unsqueeze(1)
    diff = s_i - s_j

    y = order * 2.0 - 1.0  # 1.0 if i before j, else -1.0

    loss_mat = torch.clamp(margin - y * diff, min=0.0)
    # zero out diagonal
    loss_mat = loss_mat * (1.0 - torch.eye(n, device=scores.device).unsqueeze(0))

    return loss_mat.mean()


def fitness_from_scores(scores: torch.Tensor, order: torch.Tensor) -> float:
    """Compute fraction of correctly ordered pairs (averaged over batch).

    Returns a float in [0,1].
    """
    batch, n = scores.shape
    s_i = scores.unsqueeze(2)
    s_j = scores.unsqueeze(1)
    pred = (s_i > s_j).float()
    # ignore diagonal
    mask = 1.0 - torch.eye(n, device=scores.device).unsqueeze(0)
    correct = ((pred == order).float() * mask).sum(dim=(1, 2))
    total = mask.sum(dim=(1, 2))
    return float((correct / total).mean().item())


def train(
    deck_size: int = 16,
    epochs: int = 5,
    iterations: int = 200,
    batch_size: int = 8,
    lr: float = 1e-3,
    noise_dim: int = 16,
    device: str = "cpu",
    loss_type: str = "pairwise",
):
    device = torch.device(device)
    rng = random.Random(42)

    model = TorchShuffleNet(deck_size=deck_size, noise_dim=noise_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    # Reduce LR when validation fitness plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)

    best_val_fit = -1.0
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        running_fit = 0.0
        for it in range(1, iterations + 1):
            # sample target perms
            perm = sample_target_permutation(batch_size, deck_size, rng).to(device)
            order = pairwise_order_from_perm(perm)

            # sample noise for model
            noise = torch.randn(batch_size, noise_dim, device=device)

            opt.zero_grad()
            # compute raw scores from the model (use net + embeddings) rather than
            # model.forward which returns a discrete permutation (non-differentiable)
            emb = model.card_embed.unsqueeze(0).expand(noise.size(0), -1, -1)
            noise_e = noise.unsqueeze(1).expand(-1, model.deck_size, -1)
            x = torch.cat([emb, noise_e], dim=-1)
            scores = model.net(x).squeeze(-1)

            if loss_type == "pairwise":
                loss = pairwise_hinge_loss(scores, order)
            elif loss_type == "mse" or loss_type == "mse_norm":
                # Create continuous target scores: higher means earlier in the perm
                n = model.deck_size
                pos = torch.empty_like(perm)
                for b in range(perm.size(0)):
                    pos[b, perm[b]] = torch.arange(n, device=perm.device)
                target = (n - 1) - pos.float()
                if loss_type == "mse":
                    loss = nn.functional.mse_loss(scores, target)
                else:
                    # normalize per-sample (zero mean, unit std) before MSE to focus on rank
                    eps = 1e-6
                    s_mean = scores.mean(dim=1, keepdim=True)
                    s_std = scores.std(dim=1, keepdim=True) + eps
                    t_mean = target.mean(dim=1, keepdim=True)
                    t_std = target.std(dim=1, keepdim=True) + eps
                    scores_n = (scores - s_mean) / s_std
                    target_n = (target - t_mean) / t_std
                    loss = nn.functional.mse_loss(scores_n, target_n)
            else:
                raise ValueError(f"Unknown loss_type: {loss_type}")
            loss.backward()
            # gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            running_loss += float(loss.item())
            running_fit += fitness_from_scores(scores.detach(), order)

            if it % max(1, iterations // 5) == 0:
                avg_loss = running_loss / it
                avg_fit = running_fit / it
                print(f"Epoch {epoch} iter {it}/{iterations}: avg_loss={avg_loss:.4f} avg_fit={avg_fit:.4f}")

        # End of epoch evaluation on a small held-out set
        val_perm = sample_target_permutation(16, deck_size, rng).to(device)
        val_order = pairwise_order_from_perm(val_perm)
        with torch.no_grad():
            val_noise = torch.randn(16, noise_dim, device=device)
            emb = model.card_embed.unsqueeze(0).expand(val_noise.size(0), -1, -1)
            noise_e = val_noise.unsqueeze(1).expand(-1, model.deck_size, -1)
            x = torch.cat([emb, noise_e], dim=-1)
            val_scores = model.net(x).squeeze(-1).float()
            val_fit = fitness_from_scores(val_scores, val_order)
        print(f"==> End epoch {epoch}: validation fitness={val_fit:.4f}\n")

        # Save best model by validation fitness and show one decoded permutation
        if val_fit > best_val_fit:
            best_val_fit = val_fit
            import os

            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), os.path.join("models", "best_model.pth"))
            # show a decoded permutation from the first validation sample
            perm_pred = torch.argsort(-val_scores, dim=1)
            print(f"Saved best model (val_fit={best_val_fit:.4f}) to models/best_model.pth")
            print("Example predicted perm (first sample):", perm_pred[0].tolist())

        # Step scheduler based on validation fitness
        try:
            scheduler.step(val_fit)
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--deck-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--noise-dim", type=int, default=16)
    p.add_argument("--loss-type", type=str, default="pairwise", choices=["pairwise", "mse", "mse_norm"], help="Loss to use: pairwise hinge, mse to target positions, or mse on normalized scores")
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        deck_size=args.deck_size,
        epochs=args.epochs,
        iterations=args.iterations,
        batch_size=args.batch_size,
        lr=args.lr,
        noise_dim=args.noise_dim,
        device=args.device,
    )
