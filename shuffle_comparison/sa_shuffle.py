"""
Simulated Annealing for exploring optimal shuffles.

Uses temperature-based random walk to find high-quality permutations.
"""
import random
import numpy as np
from typing import List, Optional
import math


class SimulatedAnnealingShuffle:
    """
    Simulated Annealing shuffler.
    
    Explores permutation space using temperature-controlled random walk.
    Accepts worse solutions with probability based on temperature.
    """
    
    def __init__(
        self,
        deck_size: int = 52,
        initial_temp: float = 100.0,
        final_temp: float = 0.1,
        cooling_rate: float = 0.95,
        steps_per_temp: int = 100,
        seed: Optional[int] = None
    ):
        """
        Initialize SA shuffler.
        
        Args:
            deck_size: Number of cards
            initial_temp: Starting temperature
            final_temp: Final temperature (stopping criterion)
            cooling_rate: Temperature decay rate
            steps_per_temp: Steps to take at each temperature
            seed: Random seed
        """
        self.deck_size = deck_size
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.cooling_rate = cooling_rate
        self.steps_per_temp = steps_per_temp
        self.rng = random.Random(seed)
        self.name = "Simulated Annealing"
        
        # Best solution found
        self.best_solution = None
        self.best_energy = float('inf')
        
    def _energy(self, permutation: List[int]) -> float:
        """
        Calculate energy (lower is better).
        
        Energy is inverse of shuffle quality:
        - High energy = not random (bad)
        - Low energy = very random (good)
        
        We want to minimize:
        1. Number of cards in original position
        2. Deviation of inversions from expected
        3. Runs of consecutive cards
        """
        # Cards in original position (want to minimize)
        in_position = sum(permutation[i] == i for i in range(len(permutation)))
        
        # Inversions (want to be close to n(n-1)/4)
        inversions = 0
        for i in range(len(permutation)):
            for j in range(i + 1, len(permutation)):
                if permutation[i] > permutation[j]:
                    inversions += 1
        
        expected_inversions = len(permutation) * (len(permutation) - 1) / 4
        inversion_error = abs(inversions - expected_inversions)
        
        # Consecutive runs (want to minimize)
        consecutive_runs = 0
        for i in range(len(permutation) - 1):
            if abs(permutation[i] - permutation[i + 1]) == 1:
                consecutive_runs += 1
        
        # Combined energy (normalized)
        energy = (
            in_position / len(permutation) +
            inversion_error / expected_inversions +
            consecutive_runs / len(permutation)
        )
        
        return energy
    
    def _neighbor(self, permutation: List[int]) -> List[int]:
        """Generate neighbor by swapping two random positions."""
        neighbor = permutation.copy()
        i = self.rng.randint(0, len(neighbor) - 1)
        j = self.rng.randint(0, len(neighbor) - 1)
        neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
        return neighbor
    
    def _accept_probability(self, old_energy: float, new_energy: float, temp: float) -> float:
        """Calculate probability of accepting worse solution."""
        if new_energy < old_energy:
            return 1.0
        return math.exp(-(new_energy - old_energy) / temp)
    
    def anneal(self):
        """Run simulated annealing to find good shuffle."""
        # Start with identity permutation
        current = list(range(self.deck_size))
        current_energy = self._energy(current)
        
        # Track best
        self.best_solution = current.copy()
        self.best_energy = current_energy
        
        temp = self.initial_temp
        iteration = 0
        
        while temp > self.final_temp:
            for _ in range(self.steps_per_temp):
                # Generate neighbor
                neighbor = self._neighbor(current)
                neighbor_energy = self._energy(neighbor)
                
                # Decide whether to accept
                if self.rng.random() < self._accept_probability(current_energy, neighbor_energy, temp):
                    current = neighbor
                    current_energy = neighbor_energy
                    
                    # Update best
                    if current_energy < self.best_energy:
                        self.best_solution = current.copy()
                        self.best_energy = current_energy
                
                iteration += 1
            
            # Cool down
            temp *= self.cooling_rate
            
            if iteration % 1000 == 0:
                print(f"Iteration {iteration}, Temp: {temp:.2f}, Best Energy: {self.best_energy:.4f}")
    
    def shuffle(self, deck_size: Optional[int] = None) -> List[int]:
        """
        Perform shuffle using annealing process.
        
        Each call runs a short annealing process starting from identity.
        
        Args:
            deck_size: Ignored, uses initialized deck size
            
        Returns:
            Shuffled permutation
        """
        # Run a short annealing process
        current = list(range(self.deck_size))
        current_energy = self._energy(current)
        
        temp = self.initial_temp
        steps = 0
        max_steps = 500  # Quick annealing
        
        while steps < max_steps and temp > self.final_temp:
            neighbor = self._neighbor(current)
            neighbor_energy = self._energy(neighbor)
            
            if self.rng.random() < self._accept_probability(current_energy, neighbor_energy, temp):
                current = neighbor
                current_energy = neighbor_energy
            
            temp *= 0.99
            steps += 1
        
        return current
    
    def shuffle_many(self, deck_size: int, n_shuffles: int) -> List[List[int]]:
        """
        Perform multiple shuffles using annealing.
        
        Args:
            deck_size: Number of cards
            n_shuffles: Number of shuffles
            
        Returns:
            List of shuffled permutations
        """
        return [self.shuffle() for _ in range(n_shuffles)]
