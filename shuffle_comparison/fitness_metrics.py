"""
Fitness metrics for evaluating shuffle quality.

A good shuffle should produce uniformly random permutations.
"""
import numpy as np
from typing import List, Tuple
from scipy import stats
from collections import Counter


def shannon_entropy(permutation: List[int], deck_size: int) -> float:
    """
    Calculate Shannon entropy of a permutation.
    
    Higher entropy = more randomness (better shuffle).
    Maximum entropy = log2(deck_size) for uniform distribution.
    
    Args:
        permutation: List of card positions after shuffle
        deck_size: Total number of cards
        
    Returns:
        Entropy value (0 to log2(deck_size))
    """
    # Count frequency of each position
    counts = Counter(permutation)
    probs = np.array([counts.get(i, 0) / len(permutation) for i in range(deck_size)])
    
    # Remove zeros to avoid log(0)
    probs = probs[probs > 0]
    
    # Calculate Shannon entropy
    entropy = -np.sum(probs * np.log2(probs))
    
    return entropy


def positional_entropy(permutations: List[List[int]], deck_size: int) -> float:
    """
    Calculate entropy of where each card ends up across multiple shuffles.
    
    For a perfect shuffle, each card should be equally likely to end up
    in any position.
    
    Args:
        permutations: List of shuffle results
        deck_size: Number of cards
        
    Returns:
        Average entropy across all card positions (normalized 0-1)
    """
    if not permutations:
        return 0.0
    
    # Track where each card ends up
    position_distribution = [[0] * deck_size for _ in range(deck_size)]
    
    for perm in permutations:
        for pos, card in enumerate(perm):
            position_distribution[card][pos] += 1
    
    # Calculate entropy for each card's position distribution
    entropies = []
    max_entropy = np.log2(deck_size)
    
    for card_positions in position_distribution:
        total = sum(card_positions)
        if total == 0:
            continue
        probs = np.array(card_positions) / total
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))
        entropies.append(entropy / max_entropy)  # Normalize
    
    return np.mean(entropies) if entropies else 0.0


def hamming_distance(perm1: List[int], perm2: List[int]) -> int:
    """
    Calculate Hamming distance between two permutations.
    
    Counts how many positions differ between the two.
    
    Args:
        perm1: First permutation
        perm2: Second permutation
        
    Returns:
        Number of differing positions
    """
    return sum(a != b for a, b in zip(perm1, perm2))


def mean_hamming_distance(permutations: List[List[int]]) -> float:
    """
    Calculate mean Hamming distance between consecutive shuffles.
    
    Good shuffles should have high Hamming distance between consecutive results.
    
    Args:
        permutations: List of shuffle results
        
    Returns:
        Mean Hamming distance
    """
    if len(permutations) < 2:
        return 0.0
    
    distances = []
    for i in range(len(permutations) - 1):
        distances.append(hamming_distance(permutations[i], permutations[i + 1]))
    
    return np.mean(distances)


def chi_square_uniformity_test(permutations: List[List[int]], deck_size: int) -> Tuple[float, float]:
    """
    Chi-square test for uniformity of position distribution.
    
    Tests if each card appears uniformly across all positions.
    
    Args:
        permutations: List of shuffle results
        deck_size: Number of cards
        
    Returns:
        (chi_square_statistic, p_value)
        Higher p-value = more uniform (better shuffle)
    """
    if not permutations:
        return 0.0, 0.0
    
    # Count occurrences of each card in each position
    position_counts = [[0] * deck_size for _ in range(deck_size)]
    
    for perm in permutations:
        for pos, card in enumerate(perm):
            if card < deck_size:  # Safety check
                position_counts[pos][card] += 1
    
    # Expected count for uniform distribution
    expected = len(permutations) / deck_size
    
    # Calculate chi-square statistic
    chi_squares = []
    for pos_counts in position_counts:
        for count in pos_counts:
            if expected > 0:
                chi_squares.append((count - expected) ** 2 / expected)
    
    chi_stat = sum(chi_squares)
    
    # Degrees of freedom
    df = (deck_size - 1) * (deck_size - 1)
    
    # Calculate p-value
    p_value = 1.0 - stats.chi2.cdf(chi_stat, df)
    
    return chi_stat, p_value


def inversion_count(permutation: List[int]) -> int:
    """
    Count inversions in a permutation.
    
    An inversion is a pair (i, j) where i < j but perm[i] > perm[j].
    For a random permutation, expected inversions ≈ n(n-1)/4
    
    Args:
        permutation: The permutation to analyze
        
    Returns:
        Number of inversions
    """
    inversions = 0
    n = len(permutation)
    
    for i in range(n):
        for j in range(i + 1, n):
            if permutation[i] > permutation[j]:
                inversions += 1
    
    return inversions


def inversion_fitness(permutations: List[List[int]]) -> float:
    """
    Measure how close the inversion count is to expected random value.
    
    Returns normalized fitness (0-1), where 1 is perfect randomness.
    
    Args:
        permutations: List of shuffle results
        
    Returns:
        Fitness score based on inversion distribution
    """
    if not permutations:
        return 0.0
    
    n = len(permutations[0])
    expected_inversions = n * (n - 1) / 4.0
    
    inversion_counts = [inversion_count(perm) for perm in permutations]
    mean_inversions = np.mean(inversion_counts)
    
    # Calculate deviation from expected
    deviation = abs(mean_inversions - expected_inversions) / expected_inversions
    
    # Convert to fitness (lower deviation = higher fitness)
    fitness = max(0.0, 1.0 - deviation)
    
    return fitness


def cycle_structure_entropy(permutations: List[List[int]]) -> float:
    """
    Analyze the cycle structure of permutations.
    
    Random permutations should have diverse cycle structures.
    
    Args:
        permutations: List of shuffle results
        
    Returns:
        Entropy of cycle structure distribution
    """
    cycle_structures = []
    
    for perm in permutations:
        visited = [False] * len(perm)
        cycles = []
        
        for i in range(len(perm)):
            if not visited[i]:
                cycle_len = 0
                j = i
                while not visited[j]:
                    visited[j] = True
                    j = perm[j]
                    cycle_len += 1
                cycles.append(cycle_len)
        
        # Sort to create canonical representation
        cycles.sort()
        cycle_structures.append(tuple(cycles))
    
    # Calculate entropy of cycle structure distribution
    structure_counts = Counter(cycle_structures)
    total = len(cycle_structures)
    probs = np.array([count / total for count in structure_counts.values()])
    
    entropy = -np.sum(probs * np.log2(probs + 1e-10))
    
    return entropy


def composite_fitness(permutations: List[List[int]], deck_size: int) -> dict:
    """
    Calculate all fitness metrics for a set of shuffles.
    
    Args:
        permutations: List of shuffle results
        deck_size: Number of cards
        
    Returns:
        Dictionary of all fitness metrics
    """
    if not permutations:
        return {
            'positional_entropy': 0.0,
            'mean_hamming_distance': 0.0,
            'chi_square_statistic': 0.0,
            'chi_square_p_value': 0.0,
            'inversion_fitness': 0.0,
            'cycle_structure_entropy': 0.0,
            'overall_fitness': 0.0
        }
    
    pos_entropy = positional_entropy(permutations, deck_size)
    mean_hamming = mean_hamming_distance(permutations)
    chi_stat, chi_p = chi_square_uniformity_test(permutations, deck_size)
    inv_fitness = inversion_fitness(permutations)
    cycle_entropy = cycle_structure_entropy(permutations)
    
    # Normalize mean hamming distance (max possible is deck_size)
    normalized_hamming = mean_hamming / deck_size
    
    # Overall fitness: weighted average of normalized metrics
    overall = (
        0.3 * pos_entropy +           # 30% weight
        0.2 * normalized_hamming +     # 20% weight
        0.2 * min(chi_p * 10, 1.0) +  # 20% weight (cap at 1.0)
        0.15 * inv_fitness +           # 15% weight
        0.15 * (cycle_entropy / 3.0)   # 15% weight (normalize roughly)
    )
    
    return {
        'positional_entropy': pos_entropy,
        'mean_hamming_distance': mean_hamming,
        'normalized_hamming': normalized_hamming,
        'chi_square_statistic': chi_stat,
        'chi_square_p_value': chi_p,
        'inversion_fitness': inv_fitness,
        'cycle_structure_entropy': cycle_entropy,
        'overall_fitness': overall
    }


def print_fitness_report(metrics: dict, method_name: str):
    """Pretty print fitness metrics."""
    print(f"\n{'=' * 60}")
    print(f"Fitness Report: {method_name}")
    print(f"{'=' * 60}")
    print(f"Positional Entropy:      {metrics['positional_entropy']:.4f} (target: 1.0)")
    print(f"Mean Hamming Distance:   {metrics['mean_hamming_distance']:.2f}")
    print(f"Normalized Hamming:      {metrics['normalized_hamming']:.4f} (target: ~0.63)")
    print(f"Chi-Square Statistic:    {metrics['chi_square_statistic']:.2f}")
    print(f"Chi-Square P-Value:      {metrics['chi_square_p_value']:.4f} (target: >0.05)")
    print(f"Inversion Fitness:       {metrics['inversion_fitness']:.4f} (target: 1.0)")
    print(f"Cycle Structure Entropy: {metrics['cycle_structure_entropy']:.4f}")
    print(f"{'=' * 60}")
    print(f"OVERALL FITNESS:         {metrics['overall_fitness']:.4f} (target: ~0.7-0.9)")
    print(f"{'=' * 60}\n")
