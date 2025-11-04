"""
Baseline Fisher-Yates (Knuth) shuffle implementation.

This is the gold standard for producing uniformly random permutations.
"""
import random
from typing import List, Optional


class FisherYatesShuffle:
    """
    Fisher-Yates shuffle algorithm (Knuth shuffle).
    
    This is the control/baseline - produces perfectly uniform random permutations.
    Time complexity: O(n)
    Space complexity: O(1)
    """
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize shuffler.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = random.Random(seed)
        self.name = "Fisher-Yates (Baseline)"
    
    def shuffle(self, deck_size: int) -> List[int]:
        """
        Perform Fisher-Yates shuffle.
        
        Args:
            deck_size: Number of cards to shuffle
            
        Returns:
            Shuffled permutation as list of card indices
        """
        # Start with ordered deck
        deck = list(range(deck_size))
        
        # Fisher-Yates algorithm
        for i in range(deck_size - 1, 0, -1):
            j = self.rng.randint(0, i)
            deck[i], deck[j] = deck[j], deck[i]
        
        return deck
    
    def shuffle_many(self, deck_size: int, n_shuffles: int) -> List[List[int]]:
        """
        Perform multiple shuffles.
        
        Args:
            deck_size: Number of cards
            n_shuffles: Number of shuffles to perform
            
        Returns:
            List of shuffled permutations
        """
        return [self.shuffle(deck_size) for _ in range(n_shuffles)]
