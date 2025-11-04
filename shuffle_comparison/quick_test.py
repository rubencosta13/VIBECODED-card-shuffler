"""
Quick test script with smaller parameters to validate everything works.
"""
import sys
sys.path.insert(0, '/workspaces/codespaces-blank')

from shuffle_comparison.run_comparison import ShuffleComparison

# Quick test with small parameters
print("Running quick test with smaller parameters...")
comparison = ShuffleComparison(deck_size=22, seed=42)

# Run with fewer shuffles and less training
comparison.run_experiment(n_shuffles=1000, train_evolutionary=True)
comparison.visualize_results(save_path='quick_test_plots.png')

print("\n✅ Quick test complete! Check results above.")
