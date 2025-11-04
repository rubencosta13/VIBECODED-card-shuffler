# Shuffle Algorithm Comparison Framework

A comprehensive framework for comparing different card shuffling algorithms based on their ability to produce uniformly random permutations.

## Overview

This project implements and evaluates **5 different shuffling algorithms**:

1. **Fisher-Yates (Baseline)** - The gold standard random shuffle
2. **Genetic Algorithm** - Evolves optimal swap sequences
3. **Reinforcement Learning** - Learns shuffling policy via Q-learning
4. **Simulated Annealing** - Temperature-based permutation exploration  
5. **Neural Network** - Deep learning-based shuffle generation

## Fitness Metrics

Each algorithm is evaluated using multiple metrics:

- **Positional Entropy**: Measures uniformity of card position distribution
- **Hamming Distance**: Average difference between consecutive shuffles
- **Chi-Square Test**: Statistical test for uniform distribution
- **Inversion Fitness**: Deviation from expected random inversion count
- **Cycle Structure Entropy**: Diversity of permutation cycle structures
- **Overall Fitness**: Weighted combination of all metrics (target: 0.7-0.9)

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or manually:
pip install numpy scipy pandas matplotlib seaborn torch
```

## Quick Start

Run the complete comparison:

```bash
cd shuffle_comparison
python run_comparison.py
```

This will:
1. Train evolutionary algorithms (GA, RL)
2. Run 10,000 shuffles per algorithm
3. Calculate all fitness metrics
4. Generate comparison tables and visualizations
5. Save results to JSON and create analysis report

## Project Structure

```
shuffle_comparison/
├── __init__.py                 # Package initialization
├── fitness_metrics.py          # All fitness calculation functions
├── baseline_shuffle.py         # Fisher-Yates implementation
├── genetic_shuffle.py          # Genetic Algorithm shuffler
├── rl_shuffle.py              # Reinforcement Learning agent
├── sa_shuffle.py              # Simulated Annealing shuffler
├── nn_shuffle.py              # Neural Network wrapper
├── visualizations.py          # Plotting and analysis tools
├── run_comparison.py          # Main evaluation script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Visualizing Shuffles

### Text-Based Visualization Tool

Visualize card shuffles in beautiful ASCII art format:

```bash
# Single shuffle with full deck
python visualize_shuffle.py --algorithm fisher-yates --deck-size 52

# Compare 100 shuffles
python visualize_shuffle.py --algorithm rl --shuffles 100 --deck-size 22

# Train and visualize genetic algorithm
python visualize_shuffle.py --algorithm ga --shuffles 50 --train-generations 30

# Save to specific file
python visualize_shuffle.py --algorithm sa --output my_shuffle.txt
```

**Features:**
- ✅ ASCII card art with suits (♠♥♦♣) for 52-card decks
- ✅ Before/after comparison
- ✅ Movement analysis table
- ✅ Statistics (avg distance, cards unchanged, etc.)
- ✅ Position frequency heatmaps for multiple shuffles
- ✅ Supports all 5 algorithms

**Output includes:**
1. Visual card layout before shuffle
2. Visual card layout after shuffle  
3. Movement table (where each card went)
4. Statistics (distance moved, shuffle quality)
5. Position frequency analysis (for multiple shuffles)

## Usage Examples

### Run Individual Algorithms

```python
from shuffle_comparison import FisherYatesShuffle, GeneticAlgorithmShuffle

# Fisher-Yates (baseline)
fy = FisherYatesShuffle(seed=42)
shuffled = fy.shuffle(deck_size=52)

# Genetic Algorithm
ga = GeneticAlgorithmShuffle(deck_size=52, seed=42)
ga.evolve(generations=50)  # Train first
shuffled = ga.shuffle()
```

### Calculate Fitness Metrics

```python
from shuffle_comparison import composite_fitness

# Generate some shuffles
permutations = [shuffler.shuffle(52) for _ in range(1000)]

# Calculate metrics
metrics = composite_fitness(permutations, deck_size=52)
print(f"Overall Fitness: {metrics['overall_fitness']:.4f}")
print(f"Positional Entropy: {metrics['positional_entropy']:.4f}")
```

### Create Visualizations

```python
from shuffle_comparison import create_position_heatmap

# Create heatmap showing card position distribution
create_position_heatmap(
    permutations,
    deck_size=52,
    title="My Shuffler - Position Distribution",
    save_path="my_heatmap.png"
)
```

## Evaluation Results

After running the comparison, you'll get:

1. **Console Output**: Real-time fitness reports for each algorithm
2. **JSON File** (`shuffle_comparison_results.json`): Complete metrics data
3. **Comparison Plot** (`shuffle_comparison_plots.png`): 6-panel visualization
4. **Analysis Report** (`shuffle_analysis/ANALYSIS_REPORT.txt`): Detailed analysis
5. **Heatmaps**: Position distribution for each algorithm
6. **Inversion Plots**: Statistical distribution comparisons

## Expected Performance

| Algorithm | Overall Fitness | Positional Entropy | Speed |
|-----------|----------------|-------------------|-------|
| Fisher-Yates | ~0.75-0.85 | ~0.98-1.00 | ⚡⚡⚡ |
| Genetic Algorithm | ~0.60-0.75 | ~0.85-0.95 | ⚡ |
| RL Agent | ~0.55-0.70 | ~0.80-0.90 | ⚡⚡ |
| Simulated Annealing | ~0.65-0.75 | ~0.85-0.92 | ⚡ |
| Neural Network | ~0.50-0.70 | ~0.75-0.90 | ⚡⚡⚡ |

*Note: Evolutionary algorithms improve with more training time*

## Key Findings

1. **Fisher-Yates is the gold standard** - Consistently achieves highest fitness
2. **GA and SA can approach Fisher-Yates** - With sufficient training iterations
3. **RL struggles with large state spaces** - Works better for smaller decks
4. **Neural networks need extensive training** - Require more data and epochs
5. **Trade-off exists** - Between shuffle quality and computational cost

## Customization

### Adjust Deck Size

```python
comparison = ShuffleComparison(deck_size=32, seed=42)
comparison.run_experiment(n_shuffles=5000)
```

### Tune Algorithms

```python
# Genetic Algorithm with more evolution
ga = GeneticAlgorithmShuffle(
    deck_size=52,
    population_size=200,      # Larger population
    sequence_length=150,      # More swaps
    mutation_rate=0.15        # Higher mutation
)
ga.evolve(generations=100)

# RL with extended training
rl = RLShuffleAgent(
    deck_size=52,
    learning_rate=0.2,        # Faster learning
    epsilon=0.2               # More exploration
)
rl.train(episodes=2000)
```

## Theoretical Background

### What Makes a Good Shuffle?

A "perfect" shuffle produces every permutation with equal probability (1/n!). We measure this using:

1. **Entropy**: H = -Σ p(i) log p(i), maximized when uniform
2. **Inversions**: Expected count = n(n-1)/4 for random permutations
3. **Statistical Tests**: Chi-square, Kolmogorov-Smirnov for uniformity
4. **Cycle Structure**: Random permutations have characteristic cycle patterns

### Algorithm Approaches

- **Fisher-Yates**: Provably generates uniform random permutations in O(n)
- **GA**: Evolutionary search through swap sequence space
- **RL**: Learns state-action value function for optimal swapping
- **SA**: Metropolis-Hastings sampling of permutation space
- **NN**: Learns mapping from random noise to permutations

## Contributing

To add a new shuffling algorithm:

1. Create a new file (e.g., `my_shuffle.py`)
2. Implement class with `shuffle()` and `shuffle_many()` methods
3. Add to `run_comparison.py`
4. Run evaluation and compare results!

## References

- Fisher-Yates: Knuth, "The Art of Computer Programming", Vol 2
- Genetic Algorithms: Holland, "Adaptation in Natural and Artificial Systems"
- Simulated Annealing: Kirkpatrick et al., "Optimization by Simulated Annealing"
- Q-Learning: Sutton & Barto, "Reinforcement Learning: An Introduction"

## License

MIT License - Feel free to use and modify for your research/projects!

## Questions?

Check the code comments for detailed documentation, or examine the fitness metrics to understand evaluation criteria.

---

**Happy Shuffling! 🃏🎲**
