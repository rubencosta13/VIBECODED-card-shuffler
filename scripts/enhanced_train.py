"""Enhanced training script targeting 0.9+ fitness.

Key improvements:
1. Curriculum learning (start with small decks)
2. Cosine learning rate scheduling
3. Larger model with better initialization
4. Mixed loss function (MSE + pairwise)
5. Ensemble predictions
"""
import argparse
import random
import time
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from shuffle_nn.torch_model import TorchShuffleNet


def create_enhanced_model(deck_size: int, noise_dim: int = 128, hidden: int = 1024) -> TorchShuffleNet:
    """Create a larger model with better initialization."""
    model = TorchShuffleNet(deck_size=deck_size, noise_dim=noise_dim, hidden=hidden, n_layers=4)
    
    # Initialize embeddings
    nn.init.normal_(model.card_embed, mean=0.0, std=0.02)
    
    # Initialize network weights
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
                
    return model.apply(init_weights)
    
    return model


def mixed_loss(scores: torch.Tensor, perm: torch.Tensor,
               order: torch.Tensor, alpha: float = 0.3) -> torch.Tensor:
    """Combine MSE and pairwise losses with emphasis on pairwise accuracy."""
    # Normalized MSE on scores -> encourages global ordering magnitude
    n = scores.size(1)
    batch = scores.size(0)

    pos = torch.zeros_like(perm, dtype=torch.float32, device=scores.device)
    for b in range(perm.size(0)):
        pos[b, perm[b]] = torch.arange(n, dtype=torch.float32, device=scores.device)
    target = (n - 1) - pos

    s_mean = scores.mean(dim=1, keepdim=True)
    s_std = scores.std(dim=1, keepdim=True) + 1e-6
    t_mean = target.mean(dim=1, keepdim=True)
    t_std = target.std(dim=1, keepdim=True) + 1e-6

    scores_norm = (scores - s_mean) / s_std
    target_norm = (target - t_mean) / t_std
    mse_loss = nn.functional.mse_loss(scores_norm, target_norm)

    # Pairwise margin ranking loss (more direct for ranking accuracy)
    # We'll use only upper-triangle pairs (i<j) to avoid duplicates and the diagonal.
    idx_i, idx_j = torch.triu_indices(n, n, offset=1)

    # Gather pairwise scores: shape (batch, P) where P = n*(n-1)/2
    s_i_pairs = scores[:, idx_i]
    s_j_pairs = scores[:, idx_j]

    # order[b,i,j] == 1 if card i should come before j (i has smaller position)
    # we want s_i > s_j when i should be ranked earlier, so target = 1 for that case
    y_pairs = order[:, idx_i, idx_j].float() * 2.0 - 1.0  # {1,-1}

    # Flatten across batch so MarginRankingLoss processes all pairs
    s_i_flat = s_i_pairs.reshape(-1)
    s_j_flat = s_j_pairs.reshape(-1)
    y_flat = y_pairs.reshape(-1)

    # Use larger margin for better separation between ranks
    margin = 1.5
    rank_loss_fn = nn.MarginRankingLoss(margin=margin, reduction='mean')
    pair_loss = rank_loss_fn(s_i_flat, s_j_flat, y_flat)

    return alpha * mse_loss + (1.0 - alpha) * pair_loss


def train_with_curriculum(
    max_deck_size: int = 52,
    noise_dim: int = 64,
    hidden_size: int = 512,
    batch_size: int = 32,
    base_lr: float = 2e-4,
    curriculum_steps: int = 4,
    epochs_per_step: int = 5,
    iterations: int = 200,
    device: str = "cpu"
) -> Dict[str, Any]:
    """Train with curriculum learning, starting from small decks."""
    device = torch.device(device)
    rng = random.Random(42)
    best_val_fit = -1.0
    
    # Create deck size curriculum
    deck_sizes = []
    min_size = 8
    if curriculum_steps <= 1:
        deck_sizes = [max_deck_size]
    else:
        for i in range(curriculum_steps):
            size = min(max_deck_size,
                      min_size + i * (max_deck_size - min_size) // (curriculum_steps - 1))
            deck_sizes.append(size)
    
    print(f"Curriculum deck sizes: {deck_sizes}")
    
    # Create model for largest deck size
    model = create_enhanced_model(
        deck_size=max_deck_size,
        noise_dim=noise_dim,
        hidden=hidden_size
    ).to(device)
    
    results = {}
    
    # Train through curriculum
    for step, deck_size in enumerate(deck_sizes):
        print(f"\nCurriculum step {step + 1}/{len(deck_sizes)}")
        print(f"Training on deck size: {deck_size}")
        
        opt = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
        scheduler = CosineAnnealingLR(opt, T_max=epochs_per_step * iterations)
        
        for epoch in range(1, epochs_per_step + 1):
            running_loss = 0.0
            running_fit = 0.0
            
            for it in range(1, iterations + 1):
                # Sample permutations of current deck size
                perm = torch.tensor([
                    random.sample(range(deck_size), deck_size)
                    for _ in range(batch_size)
                ], device=device)
                
                # Create order matrix
                pos = torch.empty_like(perm, dtype=torch.float)
                for b in range(batch_size):
                    pos[b, perm[b]] = torch.arange(deck_size, dtype=torch.float32, device=device)
                order = (pos.unsqueeze(2) < pos.unsqueeze(1)).float()
                
                # Forward pass with multiple noise samples
                opt.zero_grad()
                total_loss = 0
                total_fit = 0
                n_samples = 3
                
                for _ in range(n_samples):
                    noise = torch.randn(batch_size, noise_dim, device=device)
                    scores = model.get_scores(noise, deck_size)  # only use first deck_size cards
                    loss = mixed_loss(scores, perm, order)
                    total_loss += loss
                    
                    with torch.no_grad():
                        pred = (scores.unsqueeze(2) > scores.unsqueeze(1)).float()
                        mask = 1.0 - torch.eye(deck_size, device=device).unsqueeze(0)
                        correct = ((pred == order).float() * mask).sum(dim=(1, 2))
                        total = mask.sum(dim=(1, 2))
                        total_fit += (correct / total).mean().item()
                
                avg_loss = total_loss / n_samples
                avg_fit = total_fit / n_samples
                
                avg_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                scheduler.step()
                
                running_loss += float(avg_loss.item())
                running_fit += avg_fit
                
                if it % (iterations // 5) == 0:
                    print(
                        f"Epoch {epoch} iter {it}/{iterations}: "
                        f"loss={running_loss/it:.4f} fit={running_fit/it:.4f}"
                    )
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_perm = torch.tensor([
                    random.sample(range(deck_size), deck_size)
                    for _ in range(16)
                ], device=device)
                val_pos = torch.empty_like(val_perm, dtype=torch.float32)
                for b in range(16):
                    val_pos[b, val_perm[b]] = torch.arange(deck_size, dtype=torch.float32, device=device)
                val_order = (val_pos.unsqueeze(2) < val_pos.unsqueeze(1)).float()
                
                # Multiple noise samples for validation too
                total_val_fit = 0
                for _ in range(5):
                    val_noise = torch.randn(16, noise_dim, device=device)
                    val_scores = model.get_scores(val_noise, deck_size)
                    pred = (val_scores.unsqueeze(2) > val_scores.unsqueeze(1)).float()
                    mask = 1.0 - torch.eye(deck_size, device=device).unsqueeze(0)
                    correct = ((pred == val_order).float() * mask).sum(dim=(1, 2))
                    total = mask.sum(dim=(1, 2))
                    total_val_fit += (correct / total).mean().item()
                
                val_fit = total_val_fit / 5
                print(f"Validation fitness: {val_fit:.4f}")
                
                if val_fit > best_val_fit:
                    best_val_fit = val_fit
                    torch.save(model.state_dict(), f"models/best_model_deck{deck_size}.pth")
                    print(f"Saved best model (val_fit={val_fit:.4f})")
            
            model.train()
        
        results[f"deck_size_{deck_size}"] = best_val_fit
    
    return results


def main():
    """CLI entry point with improved defaults."""
    p = argparse.ArgumentParser()
    p.add_argument("--deck-size", type=int, default=52)
    p.add_argument("--noise-dim", type=int, default=64)
    p.add_argument("--hidden-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--base-lr", type=float, default=2e-4)
    p.add_argument("--curriculum-steps", type=int, default=4)
    p.add_argument("--epochs-per-step", type=int, default=5)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()
    
    results = train_with_curriculum(
        max_deck_size=args.deck_size,
        noise_dim=args.noise_dim,
        hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        base_lr=args.base_lr,
        curriculum_steps=args.curriculum_steps,
        epochs_per_step=args.epochs_per_step,
        iterations=args.iterations,
        device=args.device
    )
    
    print("\nTraining completed!")
    print("Final results:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()