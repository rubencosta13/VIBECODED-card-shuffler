"""
Advanced visualization module for shuffle analysis.

Creates heatmaps, convergence plots, and distribution analyses.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import os


def create_position_heatmap(permutations: List[List[int]], 
                           deck_size: int,
                           title: str = "Card Position Distribution",
                           save_path: str = None):
    """
    Create heatmap showing where each card ends up.
    
    Args:
        permutations: List of shuffle results
        deck_size: Number of cards
        title: Plot title
        save_path: Path to save figure
    """
    # Create matrix: rows = original card, cols = final position
    position_matrix = np.zeros((deck_size, deck_size))
    
    for perm in permutations:
        for final_pos, card in enumerate(perm):
            if card < deck_size:  # Safety check
                position_matrix[card][final_pos] += 1
    
    # Normalize to probabilities
    position_matrix = position_matrix / len(permutations)
    
    # Plot
    plt.figure(figsize=(12, 10))
    sns.heatmap(position_matrix, cmap='YlOrRd', annot=False, 
                cbar_kws={'label': 'Probability'},
                xticklabels=10, yticklabels=10)
    plt.xlabel('Final Position', fontsize=12)
    plt.ylabel('Original Card', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    
    # Add ideal uniform line
    ideal_prob = 1.0 / deck_size
    plt.text(deck_size + 1, deck_size / 2, 
             f'Uniform:\n{ideal_prob:.4f}',
             fontsize=10, va='center')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.tight_layout()
        plt.show()


def plot_convergence(metrics_history: List[Dict[str, float]],
                    title: str = "Algorithm Convergence",
                    save_path: str = None):
    """
    Plot convergence of fitness metrics over time.
    
    Args:
        metrics_history: List of metric dictionaries over time
        title: Plot title
        save_path: Path to save figure
    """
    if not metrics_history:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    iterations = list(range(len(metrics_history)))
    
    # Overall Fitness
    ax = axes[0, 0]
    fitness = [m['overall_fitness'] for m in metrics_history]
    ax.plot(iterations, fitness, 'b-', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Fitness')
    ax.set_title('Overall Fitness')
    ax.grid(True, alpha=0.3)
    
    # Positional Entropy
    ax = axes[0, 1]
    entropy = [m['positional_entropy'] for m in metrics_history]
    ax.plot(iterations, entropy, 'g-', linewidth=2)
    ax.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Target')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Entropy')
    ax.set_title('Positional Entropy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Hamming Distance
    ax = axes[1, 0]
    hamming = [m['normalized_hamming'] for m in metrics_history]
    ax.plot(iterations, hamming, 'orange', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Normalized Hamming')
    ax.set_title('Hamming Distance')
    ax.grid(True, alpha=0.3)
    
    # Chi-Square p-value
    ax = axes[1, 1]
    chi_p = [m['chi_square_p_value'] for m in metrics_history]
    ax.plot(iterations, chi_p, 'purple', linewidth=2)
    ax.axhline(y=0.05, color='r', linestyle='--', alpha=0.5, label='α=0.05')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('P-Value')
    ax.set_title('Chi-Square P-Value')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_distribution_comparison(all_permutations: Dict[str, List[List[int]]],
                                 deck_size: int,
                                 save_dir: str = 'visualizations'):
    """
    Create comprehensive distribution comparison across all methods.
    
    Args:
        all_permutations: Dict mapping method name to list of permutations
        deck_size: Number of cards
        save_dir: Directory to save figures
    """
    os.makedirs(save_dir, exist_ok=True)
    
    n_methods = len(all_permutations)
    
    # Create heatmaps for each method
    for method_name, perms in all_permutations.items():
        save_path = os.path.join(save_dir, f'heatmap_{method_name.replace(" ", "_")}.png')
        create_position_heatmap(
            perms,
            deck_size,
            title=f'{method_name} - Position Distribution',
            save_path=save_path
        )
    
    # Create comparison of first-card distribution
    fig, axes = plt.subplots(n_methods, 1, figsize=(12, 4 * n_methods))
    if n_methods == 1:
        axes = [axes]
    
    for idx, (method_name, perms) in enumerate(all_permutations.items()):
        ax = axes[idx]
        
        # Count where first card ends up
        first_card_positions = [perm[0] if perm else 0 for perm in perms]
        
        # Create histogram
        bins = np.arange(0, deck_size + 1)
        counts, _ = np.histogram(first_card_positions, bins=bins)
        
        ax.bar(range(deck_size), counts, alpha=0.7)
        ax.axhline(y=len(perms) / deck_size, color='r', linestyle='--',
                  label='Uniform expectation')
        ax.set_xlabel('Final Position')
        ax.set_ylabel('Count')
        ax.set_title(f'{method_name} - First Card Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'first_card_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Visualizations saved to: {save_dir}/")


def plot_inversion_distribution(all_permutations: Dict[str, List[List[int]]],
                                deck_size: int,
                                save_path: str = 'inversion_distribution.png'):
    """
    Plot distribution of inversion counts for each method.
    
    Args:
        all_permutations: Dict mapping method name to list of permutations
        deck_size: Number of cards
        save_path: Path to save figure
    """
    plt.figure(figsize=(14, 8))
    
    expected_inversions = deck_size * (deck_size - 1) / 4
    
    for method_name, perms in all_permutations.items():
        # Calculate inversions for each permutation
        inversions = []
        for perm in perms[:1000]:  # Sample first 1000 for speed
            inv_count = 0
            for i in range(len(perm)):
                for j in range(i + 1, len(perm)):
                    if perm[i] > perm[j]:
                        inv_count += 1
            inversions.append(inv_count)
        
        # Plot histogram
        plt.hist(inversions, bins=50, alpha=0.5, label=method_name, density=True)
    
    plt.axvline(x=expected_inversions, color='red', linestyle='--',
               linewidth=2, label=f'Expected: {expected_inversions:.0f}')
    plt.xlabel('Inversion Count', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title('Inversion Count Distribution by Method', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Inversion distribution saved to: {save_path}")


def create_comprehensive_report(results: Dict[str, Dict],
                               all_permutations: Dict[str, List[List[int]]],
                               deck_size: int,
                               save_dir: str = 'shuffle_analysis'):
    """
    Create comprehensive analysis report with all visualizations.
    
    Args:
        results: Dictionary of fitness metrics for each method
        all_permutations: Dictionary of permutations for each method
        deck_size: Number of cards
        save_dir: Directory to save all outputs
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("CREATING COMPREHENSIVE REPORT")
    print("="*70)
    
    # 1. Position heatmaps
    print("\n1. Generating position heatmaps...")
    plot_distribution_comparison(all_permutations, deck_size,
                                 save_dir=os.path.join(save_dir, 'heatmaps'))
    
    # 2. Inversion distribution
    print("2. Generating inversion distribution...")
    plot_inversion_distribution(all_permutations, deck_size,
                               save_path=os.path.join(save_dir, 'inversions.png'))
    
    # 3. Summary statistics
    print("3. Generating summary report...")
    with open(os.path.join(save_dir, 'ANALYSIS_REPORT.txt'), 'w') as f:
        f.write("="*70 + "\n")
        f.write("SHUFFLE ALGORITHM COMPARISON - DETAILED ANALYSIS\n")
        f.write("="*70 + "\n\n")
        f.write(f"Deck Size: {deck_size} cards\n")
        f.write(f"Shuffles per method: {len(next(iter(all_permutations.values())))}\n\n")
        
        # Rank methods by fitness
        ranked = sorted(results.items(), key=lambda x: x[1]['overall_fitness'], reverse=True)
        
        f.write("RANKING BY OVERALL FITNESS:\n")
        f.write("-"*70 + "\n")
        for rank, (method, metrics) in enumerate(ranked, 1):
            f.write(f"{rank}. {method}: {metrics['overall_fitness']:.4f}\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("DETAILED METRICS:\n")
        f.write("="*70 + "\n\n")
        
        for method, metrics in results.items():
            f.write(f"\n{method}:\n")
            f.write("-"*70 + "\n")
            f.write(f"  Overall Fitness:      {metrics['overall_fitness']:.4f}\n")
            f.write(f"  Positional Entropy:   {metrics['positional_entropy']:.4f} (target: 1.0)\n")
            f.write(f"  Hamming Distance:     {metrics['mean_hamming_distance']:.2f}\n")
            f.write(f"  Chi-Square p-value:   {metrics['chi_square_p_value']:.4f} (target: >0.05)\n")
            f.write(f"  Inversion Fitness:    {metrics['inversion_fitness']:.4f}\n")
            f.write(f"  Time per shuffle:     {metrics['time_per_shuffle_ms']:.4f} ms\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("CONCLUSIONS:\n")
        f.write("="*70 + "\n\n")
        
        best_method, best_metrics = ranked[0]
        f.write(f"🏆 Best Overall Fitness: {best_method}\n")
        f.write(f"   Score: {best_metrics['overall_fitness']:.4f}\n\n")
        
        fastest = min(results.items(), key=lambda x: x[1]['time_per_shuffle_ms'])
        f.write(f"⚡ Fastest Algorithm: {fastest[0]}\n")
        f.write(f"   Time: {fastest[1]['time_per_shuffle_ms']:.4f} ms/shuffle\n\n")
        
        f.write("Key Insights:\n")
        f.write("- Fisher-Yates is the theoretical gold standard\n")
        f.write("- Evolutionary algorithms may improve with more training\n")
        f.write("- Trade-off between fitness quality and computational cost\n")
        f.write("- Chi-square p-value >0.05 indicates good uniformity\n")
    
    print(f"\n✅ Comprehensive report saved to: {save_dir}/ANALYSIS_REPORT.txt")
    print("="*70)
