"""Demo for the numpy shuffle neural network.

Runs a 52-card deck through the ShuffleNet with different seeds and prints the
results. No external deep learning libraries required.
"""
from shuffle_nn.model import ShuffleNet, shuffle_deck


def make_standard_deck():
    suits = ["♠", "♥", "♦", "♣"]
    ranks = ["A"] + [str(i) for i in range(2, 11)] + ["J", "Q", "K"]
    return [r + s for s in suits for r in ranks]


def main():
    deck = make_standard_deck()
    print("Original deck (first 8 shown):", deck[:8])

    # Create a ShuffleNet instance (optional — the helper will create one if not provided)
    model = ShuffleNet(deck_size=len(deck), noise_dim=32, seed=2025)

    for s in [1, 2, 42, 999]:
        shuffled, perm = shuffle_deck(deck, seed=s, model=model, noise_dim=32)
        print(f"\nSeed {s} -> first 8 cards:")
        print(shuffled[:8])


if __name__ == '__main__':
    main()
