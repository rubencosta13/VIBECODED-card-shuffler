"""
Max-Entropy ShuffleNet
A trainable neural shuffler that learns to maximize randomness (entropy)
of its per-card score distribution.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from .layers import ResidualLinear


# -------------------------------
# Model
# -------------------------------
class TorchShuffleNet(nn.Module):
    def __init__(self, deck_size: int = 22, noise_dim: int = 128, emb_dim: int = 32, 
                 hidden: int = 1024, n_layers: int = 4, dropout: float = 0.2):
        super().__init__()
        self.deck_size = deck_size
        self.noise_dim = noise_dim
        self.emb_dim = emb_dim
        
        # Learnable card embeddings with layer norm
        self.card_embed = nn.Parameter(torch.randn(deck_size, emb_dim))
        self.emb_norm = nn.LayerNorm(emb_dim)
        
        # Build deeper network - each card processed independently
        in_dim = emb_dim + noise_dim
        layers = []
        
        # First layer
        layers.extend([
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout)
        ])
        
        # Hidden layers with residual connections
        for i in range(n_layers - 1):
            layers.extend([
                ResidualLinear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout)
            ])
        
        # Output layer
        layers.append(nn.Linear(hidden, 1))
        
        self.net = nn.Sequential(*layers)

    def forward(self, noise: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise.dim() == 1:
            noise = noise.unsqueeze(0)
        batch = noise.shape[0]

        # Apply layer norm to embeddings
        emb = self.emb_norm(self.card_embed)  # (deck_size, emb_dim)
        emb = emb.unsqueeze(0).expand(batch, -1, -1)  # (batch, deck_size, emb_dim)
        noise_e = noise.unsqueeze(1).expand(-1, self.deck_size, -1)  # (batch, deck_size, noise_dim)
        x = torch.cat([emb, noise_e], dim=-1)  # (batch, deck_size, emb_dim + noise_dim)

        # Process through network
        scores = self.net(x).squeeze(-1)  # (batch, deck_size)
        perm = torch.argsort(scores, dim=1, descending=True)
        return perm, scores
        
    def get_scores(self, noise: torch.Tensor, max_cards: Optional[int] = None) -> torch.Tensor:
        """Get raw scores for the first max_cards cards."""
        _, scores = self.forward(noise)
        if max_cards is not None:
            scores = scores[:, :max_cards]
        return scores


# -------------------------------
# Loss: maximize randomness (entropy)
# -------------------------------
def entropy_loss(scores: torch.Tensor) -> torch.Tensor:
    """Encourages uniformly random score distributions."""
    p = torch.softmax(scores, dim=1)
    entropy = -torch.sum(p * torch.log(p + 1e-8), dim=1).mean()
    return -entropy  # minimize negative entropy = maximize entropy


# -------------------------------
# Shuffle Helper
# -------------------------------
def shuffle_deck_torch(deck: List[str], seed: Optional[int] = None,
                       model: Optional[TorchShuffleNet] = None, noise_dim: int = 64) -> Tuple[List[str], List[int]]:
    if model is None:
        model = TorchShuffleNet(deck_size=len(deck), noise_dim=noise_dim)
    if seed is not None:
        g = torch.Generator().manual_seed(int(seed))
        noise = torch.randn(noise_dim, generator=g)
    else:
        noise = torch.randn(noise_dim)
    perm, _ = model(noise)
    perm = perm[0].tolist()
    shuffled = [deck[i] for i in perm]
    return shuffled, perm


# -------------------------------
# Training Function
# -------------------------------
def train_shuffler(epochs: int = 50, batch_size: int = 64, lr: float = 0.01, device: str = "auto"):
    device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else "cpu")
    model = TorchShuffleNet(deck_size=22, noise_dim=64, hidden=256).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"Training on {device} ...")
    for epoch in range(epochs):
        total_loss = 0.0
        for _ in range(200):  # iterations per epoch
            noise = torch.randn(batch_size, model.noise_dim, device=device)
            _, scores = model(noise)
            loss = entropy_loss(scores)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        avg_loss = total_loss / 200
        print(f"Epoch {epoch+1:02d}/{epochs} - Loss: {avg_loss:.5f}")
    return model


# -------------------------------
# Test Run
# -------------------------------
if __name__ == "__main__":
    deck = [f"{i+1}" for i in range(22)]
    model = train_shuffler()
    s, p = shuffle_deck_torch(deck, seed=49299292, model=model)
    print("\nFinal permutation:", p)
    print("Shuffled deck:", s)
