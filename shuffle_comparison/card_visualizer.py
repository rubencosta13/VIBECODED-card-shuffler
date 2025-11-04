"""
Text-based card shuffle visualizer.

Creates ASCII art visualizations of card positions before and after shuffling.
"""
from typing import List, Optional
import os


# Card suits and ranks
SUITS = ['♠', '♥', '♦', '♣']
RANKS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']

# ASCII card templates
CARD_TOP = "┌─────┐"
CARD_MID = "│     │"
CARD_BOT = "└─────┘"


def card_index_to_name(index: int, deck_size: int = 52) -> str:
    """
    Convert card index to name.
    
    Args:
        index: Card index (0-51 for full deck)
        deck_size: Size of deck
        
    Returns:
        Card name (e.g., "A♠", "K♥")
    """
    if deck_size == 52:
        suit_idx = index // 13
        rank_idx = index % 13
        return f"{RANKS[rank_idx]}{SUITS[suit_idx]}"
    else:
        # For smaller decks, just use numbers
        return f"#{index}"


def create_card_ascii(card_name: str, position: Optional[int] = None) -> List[str]:
    """
    Create ASCII art representation of a card.
    
    Args:
        card_name: Name of card (e.g., "A♠")
        position: Optional position number to show
        
    Returns:
        List of strings representing card lines
    """
    lines = []
    lines.append(CARD_TOP)
    
    # Card name centered
    name_line = f"│ {card_name:^3s} │"
    lines.append(name_line)
    
    if position is not None:
        pos_line = f"│ ({position:2d}) │"
        lines.append(pos_line)
    else:
        lines.append(CARD_MID)
    
    lines.append(CARD_BOT)
    return lines


def visualize_shuffle_text(
    original_deck: List[int],
    shuffled_deck: List[int],
    deck_size: int = 52,
    cards_per_row: int = 13,
    save_path: Optional[str] = None
) -> str:
    """
    Create text visualization of shuffle showing before and after.
    
    Args:
        original_deck: Original card order
        shuffled_deck: Shuffled card order
        deck_size: Number of cards
        cards_per_row: Cards to display per row
        save_path: Optional path to save visualization
        
    Returns:
        String containing full visualization
    """
    output = []
    output.append("=" * 80)
    output.append("CARD SHUFFLE VISUALIZATION")
    output.append("=" * 80)
    output.append("")
    
    # BEFORE section
    output.append("BEFORE SHUFFLE (Original Order):")
    output.append("-" * 80)
    output.append("")
    
    # Display original deck
    for row_start in range(0, deck_size, cards_per_row):
        row_end = min(row_start + cards_per_row, deck_size)
        row_cards = original_deck[row_start:row_end]
        
        # Create ASCII cards for this row
        card_lines = [create_card_ascii(card_index_to_name(card, deck_size), card) 
                     for card in row_cards]
        
        # Print each line of the cards
        for line_idx in range(len(card_lines[0])):
            line_parts = [card[line_idx] for card in card_lines]
            output.append(" ".join(line_parts))
        output.append("")
    
    output.append("")
    output.append("↓↓↓ SHUFFLE ↓↓↓")
    output.append("")
    
    # AFTER section
    output.append("AFTER SHUFFLE (New Order):")
    output.append("-" * 80)
    output.append("")
    
    # Display shuffled deck
    for row_start in range(0, deck_size, cards_per_row):
        row_end = min(row_start + cards_per_row, deck_size)
        row_cards = shuffled_deck[row_start:row_end]
        
        # Create ASCII cards for this row with position
        card_lines = [create_card_ascii(card_index_to_name(card, deck_size), row_start + i) 
                     for i, card in enumerate(row_cards)]
        
        # Print each line of the cards
        for line_idx in range(len(card_lines[0])):
            line_parts = [card[line_idx] for card in card_lines]
            output.append(" ".join(line_parts))
        output.append("")
    
    output.append("")
    output.append("=" * 80)
    output.append("MOVEMENT ANALYSIS")
    output.append("=" * 80)
    output.append("")
    
    # Show where each card moved
    output.append("Card Movement Table:")
    output.append(f"{'Card':<8} {'Original Pos':<15} {'New Pos':<12} {'Distance':<10}")
    output.append("-" * 80)
    
    for orig_pos, card in enumerate(original_deck):
        new_pos = shuffled_deck.index(card)
        distance = abs(new_pos - orig_pos)
        card_name = card_index_to_name(card, deck_size)
        output.append(f"{card_name:<8} {orig_pos:<15} {new_pos:<12} {distance:<10}")
    
    output.append("")
    
    # Statistics
    total_distance = sum(abs(shuffled_deck.index(card) - orig_pos) 
                        for orig_pos, card in enumerate(original_deck))
    avg_distance = total_distance / deck_size
    max_distance = max(abs(shuffled_deck.index(card) - orig_pos) 
                      for orig_pos, card in enumerate(original_deck))
    cards_in_place = sum(1 for orig_pos, card in enumerate(original_deck) 
                        if shuffled_deck.index(card) == orig_pos)
    
    output.append("Statistics:")
    output.append(f"  Total movement distance: {total_distance}")
    output.append(f"  Average movement: {avg_distance:.2f} positions")
    output.append(f"  Maximum movement: {max_distance} positions")
    output.append(f"  Cards still in original position: {cards_in_place}")
    output.append(f"  Shuffle quality: {((deck_size - cards_in_place) / deck_size * 100):.1f}% changed")
    output.append("")
    output.append("=" * 80)
    
    # Join all lines
    result = "\n".join(output)
    
    # Save to file if requested
    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"✅ Visualization saved to: {save_path}")
    
    return result


def visualize_multiple_shuffles(
    algorithm_name: str,
    shuffles: List[List[int]],
    deck_size: int = 52,
    save_path: Optional[str] = None
) -> str:
    """
    Visualize multiple shuffles from the same algorithm.
    
    Args:
        algorithm_name: Name of shuffle algorithm
        shuffles: List of shuffle results
        deck_size: Number of cards
        save_path: Optional path to save
        
    Returns:
        String containing visualization
    """
    output = []
    output.append("=" * 80)
    output.append(f"MULTIPLE SHUFFLE VISUALIZATION - {algorithm_name}")
    output.append("=" * 80)
    output.append(f"Number of shuffles: {len(shuffles)}")
    output.append("")
    
    # Show first few shuffles
    max_show = min(5, len(shuffles))
    
    for i, shuffle in enumerate(shuffles[:max_show]):
        output.append(f"Shuffle #{i+1}:")
        output.append("-" * 40)
        
        # Show in compact format
        cards_per_line = 13
        for row_start in range(0, deck_size, cards_per_line):
            row_end = min(row_start + cards_per_line, deck_size)
            row_cards = shuffle[row_start:row_end]
            card_names = [card_index_to_name(card, deck_size) for card in row_cards]
            output.append(" ".join(f"{card:>4}" for card in card_names))
        output.append("")
    
    if len(shuffles) > max_show:
        output.append(f"... and {len(shuffles) - max_show} more shuffles")
        output.append("")
    
    # Position heatmap (where does each card typically go?)
    output.append("=" * 80)
    output.append("CARD POSITION FREQUENCY")
    output.append("=" * 80)
    output.append("")
    output.append("Shows how often each card appears in each position")
    output.append("(Higher number = more frequent)")
    output.append("")
    
    # Count positions
    position_counts = [[0] * deck_size for _ in range(deck_size)]
    for shuffle in shuffles:
        for pos, card in enumerate(shuffle):
            if card < deck_size:
                position_counts[card][pos] += 1
    
    # Show top 10 cards
    output.append("Top 10 cards (showing first 13 positions):")
    output.append("")
    header = "Card    " + "".join(f"P{i:2d} " for i in range(min(13, deck_size)))
    output.append(header)
    output.append("-" * len(header))
    
    for card in range(min(10, deck_size)):
        card_name = card_index_to_name(card, deck_size)
        counts = position_counts[card][:min(13, deck_size)]
        row = f"{card_name:>4}:   " + "".join(f"{c:3d} " for c in counts)
        output.append(row)
    
    output.append("")
    output.append("=" * 80)
    
    result = "\n".join(output)
    
    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"✅ Multiple shuffle visualization saved to: {save_path}")
    
    return result


def demo_visualizations():
    """Run demonstration of visualization tools."""
    from baseline_shuffle import FisherYatesShuffle
    from genetic_shuffle import GeneticAlgorithmShuffle
    
    print("=" * 80)
    print("CARD SHUFFLE VISUALIZATION DEMO")
    print("=" * 80)
    print()
    
    # Create output directory
    os.makedirs('visualizations_output', exist_ok=True)
    
    # Demo 1: Single shuffle with 52 cards
    print("1. Creating single shuffle visualization (52-card deck)...")
    fy = FisherYatesShuffle(seed=42)
    original = list(range(52))
    shuffled = fy.shuffle(52)
    
    viz = visualize_shuffle_text(
        original,
        shuffled,
        deck_size=52,
        cards_per_row=13,
        save_path='visualizations_output/single_shuffle_52cards.txt'
    )
    print()
    
    # Demo 2: Small deck visualization
    print("2. Creating small deck visualization (22 cards)...")
    original_small = list(range(22))
    shuffled_small = FisherYatesShuffle(seed=123).shuffle(22)
    
    viz_small = visualize_shuffle_text(
        original_small,
        shuffled_small,
        deck_size=22,
        cards_per_row=11,
        save_path='visualizations_output/single_shuffle_22cards.txt'
    )
    print()
    
    # Demo 3: Multiple shuffles
    print("3. Creating multiple shuffle visualization...")
    fy2 = FisherYatesShuffle(seed=999)
    multiple_shuffles = fy2.shuffle_many(22, 100)
    
    viz_multiple = visualize_multiple_shuffles(
        "Fisher-Yates",
        multiple_shuffles,
        deck_size=22,
        save_path='visualizations_output/multiple_shuffles.txt'
    )
    print()
    
    # Demo 4: Compare algorithms
    print("4. Creating algorithm comparison...")
    ga = GeneticAlgorithmShuffle(deck_size=22, seed=42)
    ga.evolve(generations=20)
    ga_shuffles = ga.shuffle_many(22, 100)
    
    visualize_multiple_shuffles(
        "Genetic Algorithm",
        ga_shuffles,
        deck_size=22,
        save_path='visualizations_output/ga_shuffles.txt'
    )
    print()
    
    print("=" * 80)
    print("✅ All visualizations created in: visualizations_output/")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - single_shuffle_52cards.txt  (Full deck with card names)")
    print("  - single_shuffle_22cards.txt  (Smaller deck)")
    print("  - multiple_shuffles.txt       (Fisher-Yates x100)")
    print("  - ga_shuffles.txt             (Genetic Algorithm x100)")
    print()


if __name__ == '__main__':
    demo_visualizations()
