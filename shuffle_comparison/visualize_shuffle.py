#!/usr/bin/env python3
"""
Command-line tool to visualize card shuffles.

Usage:
  python visualize_shuffle.py [options]

Examples:
  # Visualize Fisher-Yates shuffle
  python visualize_shuffle.py --algorithm fisher-yates --deck-size 52

  # Compare multiple shuffles
  python visualize_shuffle.py --algorithm rl --shuffles 100 --deck-size 22

  # Save to specific file
  python visualize_shuffle.py --algorithm sa --output my_shuffle.txt
"""
import argparse
import sys
import os

sys.path.insert(0, '/workspaces/codespaces-blank')

from shuffle_comparison.card_visualizer import (
    visualize_shuffle_text,
    visualize_multiple_shuffles
)
from shuffle_comparison import (
    FisherYatesShuffle,
    GeneticAlgorithmShuffle,
    RLShuffleAgent,
    SimulatedAnnealingShuffle,
    NeuralNetworkShuffle
)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize card shuffles in text format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --algorithm fisher-yates --deck-size 52
  %(prog)s --algorithm ga --shuffles 50 --train-generations 30
  %(prog)s --algorithm rl --shuffles 100 --train-episodes 500
  %(prog)s --algorithm sa --deck-size 22 --output my_shuffle.txt
        """
    )
    
    parser.add_argument(
        '--algorithm', '-a',
        choices=['fisher-yates', 'fy', 'genetic', 'ga', 'rl', 'reinforcement', 'sa', 'annealing', 'nn', 'neural'],
        default='fisher-yates',
        help='Shuffle algorithm to use (default: fisher-yates)'
    )
    
    parser.add_argument(
        '--deck-size', '-d',
        type=int,
        default=52,
        help='Number of cards in deck (default: 52)'
    )
    
    parser.add_argument(
        '--shuffles', '-n',
        type=int,
        default=1,
        help='Number of shuffles to generate (default: 1 for single viz, 100 for multiple)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output file path (default: auto-generated in visualizations_output/)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    parser.add_argument(
        '--train-generations',
        type=int,
        default=50,
        help='Training generations for GA (default: 50)'
    )
    
    parser.add_argument(
        '--train-episodes',
        type=int,
        default=500,
        help='Training episodes for RL (default: 500)'
    )
    
    parser.add_argument(
        '--cards-per-row',
        type=int,
        default=None,
        help='Cards per row in visualization (default: 13 for 52 cards, 11 for smaller)'
    )
    
    args = parser.parse_args()
    
    # Default cards per row
    if args.cards_per_row is None:
        args.cards_per_row = 13 if args.deck_size >= 52 else 11
    
    # Create output directory
    os.makedirs('visualizations_output', exist_ok=True)
    
    # Map algorithm names
    algo_map = {
        'fisher-yates': 'Fisher-Yates',
        'fy': 'Fisher-Yates',
        'genetic': 'Genetic Algorithm',
        'ga': 'Genetic Algorithm',
        'rl': 'Reinforcement Learning',
        'reinforcement': 'Reinforcement Learning',
        'sa': 'Simulated Annealing',
        'annealing': 'Simulated Annealing',
        'nn': 'Neural Network',
        'neural': 'Neural Network'
    }
    
    algo_name = algo_map[args.algorithm]
    
    print(f"\n{'='*70}")
    print(f"Card Shuffle Visualizer")
    print(f"{'='*70}")
    print(f"Algorithm: {algo_name}")
    print(f"Deck Size: {args.deck_size} cards")
    print(f"Shuffles: {args.shuffles}")
    print(f"Seed: {args.seed}")
    print(f"{'='*70}\n")
    
    # Create shuffler
    if args.algorithm in ['fisher-yates', 'fy']:
        shuffler = FisherYatesShuffle(seed=args.seed)
    
    elif args.algorithm in ['genetic', 'ga']:
        print(f"Training Genetic Algorithm ({args.train_generations} generations)...")
        shuffler = GeneticAlgorithmShuffle(
            deck_size=args.deck_size,
            seed=args.seed
        )
        shuffler.evolve(generations=args.train_generations)
        print("Training complete!\n")
    
    elif args.algorithm in ['rl', 'reinforcement']:
        print(f"Training RL Agent ({args.train_episodes} episodes)...")
        shuffler = RLShuffleAgent(
            deck_size=args.deck_size,
            seed=args.seed
        )
        shuffler.train(episodes=args.train_episodes)
        print("Training complete!\n")
    
    elif args.algorithm in ['sa', 'annealing']:
        shuffler = SimulatedAnnealingShuffle(
            deck_size=args.deck_size,
            seed=args.seed
        )
    
    elif args.algorithm in ['nn', 'neural']:
        shuffler = NeuralNetworkShuffle(
            deck_size=args.deck_size,
            seed=args.seed
        )
    
    # Generate output filename if not specified
    if args.output is None:
        if args.shuffles == 1:
            args.output = f'visualizations_output/{args.algorithm}_single_{args.deck_size}cards.txt'
        else:
            args.output = f'visualizations_output/{args.algorithm}_multiple_{args.shuffles}x_{args.deck_size}cards.txt'
    
    # Generate visualization
    if args.shuffles == 1:
        print("Generating single shuffle visualization...")
        original = list(range(args.deck_size))
        shuffled = shuffler.shuffle(args.deck_size)
        
        viz = visualize_shuffle_text(
            original,
            shuffled,
            deck_size=args.deck_size,
            cards_per_row=args.cards_per_row,
            save_path=args.output
        )
        
        # Print to console too
        print("\nPreview:")
        print("="*70)
        print(viz[:2000])  # First 2000 chars
        if len(viz) > 2000:
            print("\n... (see full output in file) ...\n")
    
    else:
        print(f"Generating {args.shuffles} shuffles...")
        shuffles = shuffler.shuffle_many(args.deck_size, args.shuffles)
        
        viz = visualize_multiple_shuffles(
            algo_name,
            shuffles,
            deck_size=args.deck_size,
            save_path=args.output
        )
        
        # Print preview
        print("\nPreview:")
        print("="*70)
        print(viz[:1500])  # First 1500 chars
        if len(viz) > 1500:
            print("\n... (see full output in file) ...\n")
    
    print(f"\n{'='*70}")
    print(f"✅ Visualization saved to: {args.output}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
