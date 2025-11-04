"""
Main evaluation framework for comparing shuffle algorithms.

Runs all algorithms and compares their fitness metrics.
"""
import time
import json
from typing import Dict, List, Any
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from baseline_shuffle import FisherYatesShuffle
from genetic_shuffle import GeneticAlgorithmShuffle
from rl_shuffle import RLShuffleAgent
from sa_shuffle import SimulatedAnnealingShuffle
from nn_shuffle import NeuralNetworkShuffle
from fitness_metrics import composite_fitness, print_fitness_report


class ShuffleComparison:
    """
    Framework for comparing different shuffle algorithms.
    """
    
    def __init__(self, deck_size: int = 52, seed: int = 42):
        """
        Initialize comparison framework.
        
        Args:
            deck_size: Number of cards to shuffle
            seed: Random seed for reproducibility
        """
        self.deck_size = deck_size
        self.seed = seed
        self.results = {}
        
    def run_experiment(
        self,
        n_shuffles: int = 10000,
        train_evolutionary: bool = True
    ):
        """
        Run comparison experiment across all algorithms.
        
        Args:
            n_shuffles: Number of shuffles to perform per algorithm
            train_evolutionary: Whether to train evolutionary algorithms first
        """
        print(f"\n{'='*70}")
        print(f"SHUFFLE ALGORITHM COMPARISON")
        print(f"Deck Size: {self.deck_size} cards")
        print(f"Shuffles per method: {n_shuffles}")
        print(f"{'='*70}\n")
        
        algorithms = []
        
        # 1. Baseline: Fisher-Yates
        print("\n[1/5] Fisher-Yates Shuffle (Baseline)")
        print("-" * 70)
        fisher_yates = FisherYatesShuffle(seed=self.seed)
        algorithms.append(('Fisher-Yates (Baseline)', fisher_yates))
        
        # 2. Genetic Algorithm
        print("\n[2/5] Genetic Algorithm")
        print("-" * 70)
        ga = GeneticAlgorithmShuffle(
            deck_size=self.deck_size,
            population_size=100,
            sequence_length=self.deck_size * 2,
            seed=self.seed
        )
        if train_evolutionary:
            print("Training GA...")
            ga.evolve(generations=50)
        algorithms.append(('Genetic Algorithm', ga))
        
        # 3. Reinforcement Learning
        print("\n[3/5] Reinforcement Learning")
        print("-" * 70)
        rl = RLShuffleAgent(
            deck_size=self.deck_size,
            n_swaps=self.deck_size * 2,
            seed=self.seed
        )
        if train_evolutionary:
            print("Training RL agent...")
            rl.train(episodes=500)
        algorithms.append(('Reinforcement Learning', rl))
        
        # 4. Simulated Annealing
        print("\n[4/5] Simulated Annealing")
        print("-" * 70)
        sa = SimulatedAnnealingShuffle(
            deck_size=self.deck_size,
            seed=self.seed
        )
        algorithms.append(('Simulated Annealing', sa))
        
        # 5. Neural Network
        print("\n[5/5] Neural Network")
        print("-" * 70)
        try:
            nn = NeuralNetworkShuffle(
                deck_size=self.deck_size,
                seed=self.seed
            )
            algorithms.append(('Neural Network', nn))
        except Exception as e:
            print(f"Warning: Could not initialize Neural Network: {e}")
        
        # Run evaluations
        print("\n" + "="*70)
        print("RUNNING EVALUATIONS")
        print("="*70)
        
        for name, algorithm in algorithms:
            print(f"\nEvaluating {name}...")
            start_time = time.time()
            
            # Generate shuffles
            permutations = algorithm.shuffle_many(self.deck_size, n_shuffles)
            
            # Calculate metrics
            metrics = composite_fitness(permutations, self.deck_size)
            metrics['time_seconds'] = time.time() - start_time
            metrics['time_per_shuffle_ms'] = (metrics['time_seconds'] / n_shuffles) * 1000
            
            self.results[name] = metrics
            
            print_fitness_report(metrics, name)
            print(f"Time: {metrics['time_seconds']:.2f}s "
                  f"({metrics['time_per_shuffle_ms']:.4f}ms per shuffle)")
        
        # Generate comparison
        self.generate_comparison_table()
        
    def generate_comparison_table(self):
        """Generate and display comparison table."""
        print("\n" + "="*70)
        print("PERFORMANCE COMPARISON TABLE")
        print("="*70 + "\n")
        
        # Create DataFrame
        df_data = []
        for name, metrics in self.results.items():
            df_data.append({
                'Algorithm': name,
                'Overall Fitness': f"{metrics['overall_fitness']:.4f}",
                'Positional Entropy': f"{metrics['positional_entropy']:.4f}",
                'Hamming Distance': f"{metrics['mean_hamming_distance']:.2f}",
                'Chi-Square p-value': f"{metrics['chi_square_p_value']:.4f}",
                'Inversion Fitness': f"{metrics['inversion_fitness']:.4f}",
                'Time (s)': f"{metrics['time_seconds']:.2f}",
                'Time/Shuffle (ms)': f"{metrics['time_per_shuffle_ms']:.4f}"
            })
        
        df = pd.DataFrame(df_data)
        print(df.to_string(index=False))
        print("\n" + "="*70 + "\n")
        
        # Find best
        best_algo = max(self.results.items(), key=lambda x: x[1]['overall_fitness'])
        print(f"🏆 BEST OVERALL FITNESS: {best_algo[0]}")
        print(f"   Fitness Score: {best_algo[1]['overall_fitness']:.4f}")
        
        fastest_algo = min(self.results.items(), key=lambda x: x[1]['time_per_shuffle_ms'])
        print(f"\n⚡ FASTEST ALGORITHM: {fastest_algo[0]}")
        print(f"   Time per Shuffle: {fastest_algo[1]['time_per_shuffle_ms']:.4f}ms")
        
        print("\n" + "="*70)
        
        # Save results
        with open('shuffle_comparison_results.json', 'w') as f:
            json.dump(self.results, f, indent=2)
        print("\n📊 Results saved to: shuffle_comparison_results.json")
        
        return df
    
    def visualize_results(self, save_path: str = 'shuffle_comparison_plots.png'):
        """
        Create visualizations of results.
        
        Args:
            save_path: Path to save visualization
        """
        if not self.results:
            print("No results to visualize. Run experiment first.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Shuffle Algorithm Comparison (n={self.deck_size} cards)', 
                     fontsize=16, fontweight='bold')
        
        algorithms = list(self.results.keys())
        
        # 1. Overall Fitness
        ax = axes[0, 0]
        fitness_scores = [self.results[alg]['overall_fitness'] for alg in algorithms]
        colors = plt.cm.viridis(np.linspace(0, 1, len(algorithms)))
        bars = ax.barh(algorithms, fitness_scores, color=colors)
        ax.set_xlabel('Overall Fitness Score')
        ax.set_title('Overall Fitness Comparison')
        ax.set_xlim(0, 1.0)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, 
                   f'{fitness_scores[i]:.3f}',
                   ha='left', va='center', fontweight='bold')
        
        # 2. Positional Entropy
        ax = axes[0, 1]
        entropy_scores = [self.results[alg]['positional_entropy'] for alg in algorithms]
        ax.barh(algorithms, entropy_scores, color=colors)
        ax.set_xlabel('Positional Entropy (target: 1.0)')
        ax.set_title('Positional Entropy')
        ax.set_xlim(0, 1.0)
        ax.axvline(x=1.0, color='red', linestyle='--', alpha=0.5, label='Target')
        
        # 3. Hamming Distance
        ax = axes[0, 2]
        hamming_scores = [self.results[alg]['normalized_hamming'] for alg in algorithms]
        ax.barh(algorithms, hamming_scores, color=colors)
        ax.set_xlabel('Normalized Hamming Distance')
        ax.set_title('Mean Hamming Distance')
        ax.set_xlim(0, 1.0)
        
        # 4. Chi-Square P-Value
        ax = axes[1, 0]
        chi_p_values = [self.results[alg]['chi_square_p_value'] for alg in algorithms]
        ax.barh(algorithms, chi_p_values, color=colors)
        ax.set_xlabel('Chi-Square P-Value (target: >0.05)')
        ax.set_title('Uniformity Test (Chi-Square)')
        ax.axvline(x=0.05, color='red', linestyle='--', alpha=0.5, label='α=0.05')
        ax.legend()
        
        # 5. Inversion Fitness
        ax = axes[1, 1]
        inversion_scores = [self.results[alg]['inversion_fitness'] for alg in algorithms]
        ax.barh(algorithms, inversion_scores, color=colors)
        ax.set_xlabel('Inversion Fitness (target: 1.0)')
        ax.set_title('Inversion Count Fitness')
        ax.set_xlim(0, 1.0)
        
        # 6. Performance (Time)
        ax = axes[1, 2]
        time_per_shuffle = [self.results[alg]['time_per_shuffle_ms'] for alg in algorithms]
        ax.barh(algorithms, time_per_shuffle, color=colors)
        ax.set_xlabel('Time per Shuffle (ms)')
        ax.set_title('Performance')
        ax.set_xscale('log')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📈 Visualizations saved to: {save_path}")
        plt.close()


def main():
    """Run main comparison experiment."""
    # Experiment parameters
    DECK_SIZE = 52
    N_SHUFFLES = 10000
    SEED = 42
    
    # Create and run comparison
    comparison = ShuffleComparison(deck_size=DECK_SIZE, seed=SEED)
    comparison.run_experiment(n_shuffles=N_SHUFFLES, train_evolutionary=True)
    comparison.visualize_results()
    
    print("\n✅ Experiment complete!")
    print("\nKey Findings:")
    print("=" * 70)
    print("1. Fisher-Yates is the gold standard (baseline)")
    print("2. Check which algorithm achieved highest overall fitness")
    print("3. Consider trade-offs between fitness and computational cost")
    print("4. Evolutionary algorithms may improve with more training")
    print("=" * 70)


if __name__ == '__main__':
    main()
