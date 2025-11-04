"""
Full-scale experiment: 52-card deck with 10,000 shuffles per algorithm.

WARNING: This takes significant time (30-60 minutes depending on hardware).
For quick testing, use quick_test.py instead.
"""
import sys
sys.path.insert(0, '/workspaces/codespaces-blank')

from shuffle_comparison.run_comparison import ShuffleComparison
from shuffle_comparison.visualizations import create_comprehensive_report
import time

def main():
    print("="*70)
    print("FULL-SCALE SHUFFLE COMPARISON EXPERIMENT")
    print("="*70)
    print("\nParameters:")
    print("  - Deck Size: 52 cards")
    print("  - Shuffles per method: 10,000")
    print("  - Training: Enabled for evolutionary algorithms")
    print("\nEstimated time: 30-60 minutes")
    print("\nPress Ctrl+C to cancel, or wait 5 seconds to continue...")
    print("="*70 + "\n")
    
    try:
        time.sleep(5)
    except KeyboardInterrupt:
        print("\n\nExperiment cancelled.")
        return
    
    # Create comparison with full parameters
    comparison = ShuffleComparison(deck_size=52, seed=42)
    
    # Run full experiment
    start_time = time.time()
    comparison.run_experiment(n_shuffles=10000, train_evolutionary=True)
    total_time = time.time() - start_time
    
    # Generate visualizations
    comparison.visualize_results(save_path='full_comparison_plots.png')
    
    # Create comprehensive report with all visualizations
    print("\n" + "="*70)
    print("CREATING COMPREHENSIVE ANALYSIS")
    print("="*70 + "\n")
    
    # Collect permutations for detailed analysis
    print("Generating additional shuffles for detailed analysis...")
    all_permutations = {}
    
    from shuffle_comparison import (
        FisherYatesShuffle,
        GeneticAlgorithmShuffle,
        RLShuffleAgent,
        SimulatedAnnealingShuffle,
        NeuralNetworkShuffle
    )
    
    # Generate 1000 samples for detailed visualization
    sample_size = 1000
    
    fy = FisherYatesShuffle(seed=42)
    all_permutations['Fisher-Yates'] = fy.shuffle_many(52, sample_size)
    
    ga = GeneticAlgorithmShuffle(deck_size=52, seed=42)
    ga.evolve(generations=50)
    all_permutations['Genetic Algorithm'] = ga.shuffle_many(52, sample_size)
    
    rl = RLShuffleAgent(deck_size=52, seed=42)
    rl.train(episodes=500)
    all_permutations['Reinforcement Learning'] = rl.shuffle_many(52, sample_size)
    
    sa = SimulatedAnnealingShuffle(deck_size=52, seed=42)
    all_permutations['Simulated Annealing'] = sa.shuffle_many(52, sample_size)
    
    try:
        nn = NeuralNetworkShuffle(deck_size=52, seed=42)
        all_permutations['Neural Network'] = nn.shuffle_many(52, sample_size)
    except Exception as e:
        print(f"Warning: Neural Network skipped: {e}")
    
    # Create comprehensive report
    create_comprehensive_report(
        comparison.results,
        all_permutations,
        deck_size=52,
        save_dir='full_shuffle_analysis'
    )
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE!")
    print("="*70)
    print(f"\nTotal time: {total_time/60:.1f} minutes")
    print("\nGenerated files:")
    print("  - shuffle_comparison_results.json")
    print("  - full_comparison_plots.png")
    print("  - full_shuffle_analysis/ (detailed analysis)")
    print("    - ANALYSIS_REPORT.txt")
    print("    - heatmaps/")
    print("    - inversions.png")
    print("    - first_card_distribution.png")
    print("\n" + "="*70 + "\n")

if __name__ == '__main__':
    main()
