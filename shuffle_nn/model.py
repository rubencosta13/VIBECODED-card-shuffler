import numpy as np
from typing import List, Tuple, Optional

class ShuffleNet:
    def __init__(self, deck_size=52, noise_dim=32, hidden=256, emb_dim=32, seed=None):
        rng = np.random.RandomState(seed)
        self.deck_size, self.noise_dim, self.emb_dim = deck_size, noise_dim, emb_dim
        self.card_embed = rng.randn(deck_size, emb_dim) * 0.5
        self.W1 = rng.randn(emb_dim + noise_dim, hidden) / np.sqrt(emb_dim + noise_dim)
        self.b1 = np.zeros(hidden)
        self.W2 = rng.randn(hidden, hidden) / np.sqrt(hidden)
        self.b2 = np.zeros(hidden)
        self.W3 = rng.randn(hidden, 1) / np.sqrt(hidden)
        self.b3 = np.zeros(1)

    def forward(self, noise: np.ndarray, n_noise: int = 1) -> np.ndarray:
        if noise.ndim == 1:
            noise = noise[np.newaxis, :]
        batch = noise.shape[0]
        scores_total = np.zeros((batch, self.deck_size))
        for _ in range(n_noise):
            x = np.concatenate([np.tile(self.card_embed[np.newaxis], (batch, 1, 1)),
                                np.tile(noise[:, np.newaxis, :], (1, self.deck_size, 1))], axis=-1)
            h = x @ self.W1 + self.b1
            h = np.where(h > 0, h, 0.01 * h)
            h = h @ self.W2 + self.b2
            h = np.where(h > 0, h, 0.01 * h)
            scores_total += (h @ self.W3 + self.b3).squeeze(-1)
        perm = np.argsort(-scores_total, axis=1)
        return perm

def shuffle_deck(deck: List[str], seed: Optional[int] = None, model: Optional[ShuffleNet] = None, noise_dim=32, n_noise=1) -> Tuple[List[str], List[int]]:
    if model is None:
        model = ShuffleNet(deck_size=len(deck), noise_dim=noise_dim, seed=1234)
    rng = np.random.RandomState(int(seed)) if seed is not None else np.random.RandomState()
    noise = rng.randn(model.noise_dim)
    perm = model.forward(noise, n_noise=n_noise)[0].tolist()
    shuffled = [deck[i] for i in perm]
    return shuffled, perm

# -----------------------------
# Fitness function
# -----------------------------
def permutation_entropy(perm: List[int], deck_size: int) -> float:
    counts = np.zeros(deck_size)
    for i, pos in enumerate(perm):
        counts[pos] += 1
    p = counts / counts.sum()
    entropy = -np.sum(p * np.log(p + 1e-8))
    max_entropy = np.log(deck_size)
    return entropy / max_entropy

def shuffle_fitness(model: ShuffleNet, deck_size: int = 52, n_trials: int = 10, n_noise: int = 1) -> float:
    rng = np.random.RandomState(42)
    total_entropy = 0.0
    for i in range(n_trials):
        noise = rng.randn(model.noise_dim)
        perm = model.forward(noise, n_noise=n_noise)[0].tolist()
        e = permutation_entropy(perm, deck_size)
        total_entropy += e
        print(f"Trial {i+1}: Entropy = {e:.4f}")
    avg_entropy = total_entropy / n_trials
    print(f"Average fitness (entropy) over {n_trials} trials: {avg_entropy:.4f}")
    return avg_entropy

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    deck = [str(i) for i in range(1, 52)]
    model = ShuffleNet(deck_size=len(deck), noise_dim=320, hidden=256, emb_dim=32, seed=133322234)
    s, p = shuffle_deck(deck, seed=42, model=model, n_noise=3)
    print("\nShuffled deck:", s)
    print("Permutation:", p)
    print("\nFitness values:")
    shuffle_fitness(model, deck_size=len(deck), n_trials=100, n_noise=3)
