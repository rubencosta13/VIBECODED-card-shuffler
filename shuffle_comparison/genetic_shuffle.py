"""
Genetic Algorithm for evolving optimal shuffle sequences.

The GA evolves sequences of swap operations to maximize shuffle quality.
"""
import random
import numpy as np
from typing import List, Tuple, Optional
from copy import deepcopy


class GeneticAlgorithmShuffle:
    """
    Genetic Algorithm that evolves sequences of shuffle operations.
    
    Each individual is a sequence of swap operations.
    Fitness is measured by how random the resulting permutation is.
    """
    
    def __init__(
        self,
        deck_size: int = 52,
        population_size: int = 100,
        sequence_length: int = 100,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.7,
        elite_size: int = 10,
        seed: Optional[int] = None
    ):
        """
        Initialize GA shuffler.
        
        Args:
            deck_size: Number of cards
            population_size: Size of population
            sequence_length: Number of swap operations per individual
            mutation_rate: Probability of mutation
            crossover_rate: Probability of crossover
            elite_size: Number of elite individuals to preserve
            seed: Random seed
        """
        self.deck_size = deck_size
        self.population_size = population_size
        self.sequence_length = sequence_length
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.rng = random.Random(seed)
        self.name = "Genetic Algorithm"
        
        # Initialize population
        self.population = self._init_population()
        self.best_individual = None
        self.generation = 0
    
    def _init_population(self) -> List[List[Tuple[int, int]]]:
        """Initialize random population of swap sequences."""
        population = []
        for _ in range(self.population_size):
            individual = [
                (self.rng.randint(0, self.deck_size - 1),
                 self.rng.randint(0, self.deck_size - 1))
                for _ in range(self.sequence_length)
            ]
            population.append(individual)
        return population
    
    def _apply_swaps(self, swaps: List[Tuple[int, int]]) -> List[int]:
        """Apply sequence of swaps to get final permutation."""
        deck = list(range(self.deck_size))
        for i, j in swaps:
            if i < len(deck) and j < len(deck):
                deck[i], deck[j] = deck[j], deck[i]
        return deck
    
    def _fitness(self, individual: List[Tuple[int, int]]) -> float:
        """
        Calculate fitness of an individual.
        
        Fitness based on:
        1. Hamming distance from identity permutation
        2. Number of inversions (should be ~n(n-1)/4)
        3. Unique positions touched
        """
        perm = self._apply_swaps(individual)
        
        # Hamming distance from identity
        hamming = sum(perm[i] != i for i in range(self.deck_size))
        hamming_fitness = hamming / self.deck_size
        
        # Inversion count fitness
        inversions = 0
        for i in range(self.deck_size):
            for j in range(i + 1, self.deck_size):
                if perm[i] > perm[j]:
                    inversions += 1
        
        expected_inversions = self.deck_size * (self.deck_size - 1) / 4
        inversion_fitness = 1.0 - abs(inversions - expected_inversions) / expected_inversions
        
        # Position coverage
        positions_touched = len(set([i for i, j in individual] + [j for i, j in individual]))
        coverage_fitness = positions_touched / self.deck_size
        
        # Combined fitness
        fitness = 0.4 * hamming_fitness + 0.4 * inversion_fitness + 0.2 * coverage_fitness
        
        return fitness
    
    def _select_parents(self, fitness_scores: List[float]) -> List[Tuple[int, int]]:
        """Tournament selection for parent pairs."""
        parents = []
        tournament_size = 5
        
        for _ in range(self.population_size // 2):
            # Select two parents via tournament
            parent_indices = []
            for _ in range(2):
                tournament = self.rng.sample(range(self.population_size), tournament_size)
                winner = max(tournament, key=lambda i: fitness_scores[i])
                parent_indices.append(winner)
            parents.append(tuple(parent_indices))
        
        return parents
    
    def _crossover(
        self,
        parent1: List[Tuple[int, int]],
        parent2: List[Tuple[int, int]]
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Perform two-point crossover."""
        if self.rng.random() > self.crossover_rate:
            return deepcopy(parent1), deepcopy(parent2)
        
        point1 = self.rng.randint(0, self.sequence_length - 1)
        point2 = self.rng.randint(point1, self.sequence_length)
        
        child1 = parent1[:point1] + parent2[point1:point2] + parent1[point2:]
        child2 = parent2[:point1] + parent1[point1:point2] + parent2[point2:]
        
        return child1, child2
    
    def _mutate(self, individual: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Mutate an individual by changing some swaps."""
        mutated = deepcopy(individual)
        
        for i in range(self.sequence_length):
            if self.rng.random() < self.mutation_rate:
                mutated[i] = (
                    self.rng.randint(0, self.deck_size - 1),
                    self.rng.randint(0, self.deck_size - 1)
                )
        
        return mutated
    
    def evolve(self, generations: int = 50):
        """Evolve the population for a number of generations."""
        for gen in range(generations):
            # Calculate fitness for all individuals
            fitness_scores = [self._fitness(ind) for ind in self.population]
            
            # Sort by fitness
            sorted_indices = sorted(range(len(fitness_scores)),
                                   key=lambda i: fitness_scores[i],
                                   reverse=True)
            
            # Keep elite individuals
            new_population = [self.population[i] for i in sorted_indices[:self.elite_size]]
            
            # Select parents and create offspring
            parent_pairs = self._select_parents(fitness_scores)
            
            for p1_idx, p2_idx in parent_pairs:
                parent1 = self.population[p1_idx]
                parent2 = self.population[p2_idx]
                
                child1, child2 = self._crossover(parent1, parent2)
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)
                
                new_population.extend([child1, child2])
                
                if len(new_population) >= self.population_size:
                    break
            
            # Trim to population size
            self.population = new_population[:self.population_size]
            
            # Track best individual
            best_fitness = max(fitness_scores)
            best_idx = fitness_scores.index(best_fitness)
            self.best_individual = self.population[sorted_indices[0]]
            
            self.generation += 1
            
            if gen % 10 == 0:
                print(f"Generation {gen}: Best fitness = {best_fitness:.4f}")
    
    def shuffle(self, deck_size: Optional[int] = None) -> List[int]:
        """
        Perform shuffle using best evolved sequence.
        
        Args:
            deck_size: Ignored, uses initialized deck size
            
        Returns:
            Shuffled permutation
        """
        if self.best_individual is None:
            # Use random individual if not evolved yet
            return self._apply_swaps(self.rng.choice(self.population))
        return self._apply_swaps(self.best_individual)
    
    def shuffle_many(self, deck_size: int, n_shuffles: int) -> List[List[int]]:
        """
        Perform multiple shuffles using best individual with noise.
        
        Args:
            deck_size: Number of cards
            n_shuffles: Number of shuffles
            
        Returns:
            List of shuffled permutations
        """
        results = []
        for _ in range(n_shuffles):
            # Add some randomness by occasionally using non-best individuals
            if self.rng.random() < 0.1 and len(self.population) > 1:
                # Use a random good individual (top 20%)
                idx = self.rng.randint(0, max(1, len(self.population) // 5 - 1))
                individual = self.population[idx]
            else:
                individual = self.best_individual if self.best_individual else self.population[0]
            
            results.append(self._apply_swaps(individual))
        
        return results
