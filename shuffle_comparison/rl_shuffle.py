"""
Reinforcement Learning agent for learning optimal shuffling policy.

Uses Q-learning to learn swap sequences that maximize shuffle quality.
"""
import random
import numpy as np
from typing import List, Tuple, Optional
from collections import defaultdict


class RLShuffleAgent:
    """
    Q-Learning agent that learns to shuffle cards.
    
    State: current permutation (represented as tuple)
    Action: swap two positions (i, j)
    Reward: improvement in shuffle quality
    """
    
    def __init__(
        self,
        deck_size: int = 52,
        n_swaps: int = 100,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.995,
        seed: Optional[int] = None
    ):
        """
        Initialize RL agent.
        
        Args:
            deck_size: Number of cards
            n_swaps: Number of swaps per shuffle episode
            learning_rate: Learning rate for Q-updates
            discount_factor: Discount factor for future rewards
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay rate
            seed: Random seed
        """
        self.deck_size = deck_size
        self.n_swaps = n_swaps
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)
        self.name = "Reinforcement Learning"
        
        # Q-table: maps (state_features, action) -> value
        # Use simplified state representation due to huge state space
        self.q_table = defaultdict(float)
        
        # Track learned policy (common swap patterns)
        self.learned_swaps = []
        self.training_episodes = 0
    
    def _state_features(self, deck: List[int]) -> Tuple:
        """
        Extract features from current deck state.
        
        Since full state space is huge (n!), we use features:
        - Number of cards in correct position
        - Inversion count
        - Max displacement of any card
        """
        correct_positions = sum(deck[i] == i for i in range(len(deck)))
        
        inversions = 0
        for i in range(len(deck)):
            for j in range(i + 1, len(deck)):
                if deck[i] > deck[j]:
                    inversions += 1
        
        max_displacement = max(abs(deck[i] - i) for i in range(len(deck)))
        
        # Discretize features
        return (
            correct_positions // 5,  # Buckets of 5
            inversions // 10,        # Buckets of 10
            max_displacement // 3    # Buckets of 3
        )
    
    def _reward(self, old_deck: List[int], new_deck: List[int]) -> float:
        """
        Calculate reward for transitioning from old_deck to new_deck.
        
        Reward is based on improvement in randomness metrics.
        """
        # Hamming distance from identity
        old_hamming = sum(old_deck[i] != i for i in range(len(old_deck)))
        new_hamming = sum(new_deck[i] != i for i in range(len(new_deck)))
        
        # Inversions (target is n(n-1)/4)
        old_inv = sum(1 for i in range(len(old_deck)) 
                     for j in range(i + 1, len(old_deck)) 
                     if old_deck[i] > old_deck[j])
        new_inv = sum(1 for i in range(len(new_deck)) 
                     for j in range(i + 1, len(new_deck)) 
                     if new_deck[i] > new_deck[j])
        
        target_inv = len(new_deck) * (len(new_deck) - 1) / 4
        
        old_inv_error = abs(old_inv - target_inv)
        new_inv_error = abs(new_inv - target_inv)
        
        # Reward improvement
        hamming_reward = (new_hamming - old_hamming) / len(new_deck)
        inversion_reward = (old_inv_error - new_inv_error) / target_inv
        
        return hamming_reward + inversion_reward
    
    def _select_action(self, state_features: Tuple, explore: bool = True) -> Tuple[int, int]:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state_features: Current state features
            explore: Whether to use exploration
            
        Returns:
            (i, j) swap indices
        """
        if explore and self.rng.random() < self.epsilon:
            # Explore: random swap
            i = self.rng.randint(0, self.deck_size - 1)
            j = self.rng.randint(0, self.deck_size - 1)
            return (i, j)
        
        # Exploit: choose best action from Q-table
        best_action = None
        best_value = float('-inf')
        
        # Sample some random actions and pick best
        for _ in range(20):
            i = self.rng.randint(0, self.deck_size - 1)
            j = self.rng.randint(0, self.deck_size - 1)
            action = (min(i, j), max(i, j))  # Normalize
            
            q_value = self.q_table.get((state_features, action), 0.0)
            
            if q_value > best_value:
                best_value = q_value
                best_action = action
        
        if best_action is None:
            # Fallback
            i = self.rng.randint(0, self.deck_size - 1)
            j = self.rng.randint(0, self.deck_size - 1)
            best_action = (i, j)
        
        return best_action
    
    def train_episode(self):
        """Train for one episode (one complete shuffle)."""
        deck = list(range(self.deck_size))
        episode_swaps = []
        
        for step in range(self.n_swaps):
            # Get current state
            state = self._state_features(deck)
            
            # Select and perform action
            action = self._select_action(state, explore=True)
            i, j = action
            
            old_deck = deck.copy()
            deck[i], deck[j] = deck[j], deck[i]
            
            # Get reward and next state
            reward = self._reward(old_deck, deck)
            next_state = self._state_features(deck)
            
            # Q-learning update
            current_q = self.q_table.get((state, action), 0.0)
            
            # Find max Q-value for next state
            max_next_q = 0.0
            for _ in range(10):  # Sample actions
                sample_i = self.rng.randint(0, self.deck_size - 1)
                sample_j = self.rng.randint(0, self.deck_size - 1)
                sample_action = (min(sample_i, sample_j), max(sample_i, sample_j))
                next_q = self.q_table.get((next_state, sample_action), 0.0)
                max_next_q = max(max_next_q, next_q)
            
            # Update Q-value
            new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
            self.q_table[(state, action)] = new_q
            
            episode_swaps.append(action)
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        # Store learned pattern
        if len(self.learned_swaps) < 10:
            self.learned_swaps.append(episode_swaps)
        else:
            # Replace worst pattern
            self.learned_swaps[self.training_episodes % 10] = episode_swaps
        
        self.training_episodes += 1
    
    def train(self, episodes: int = 1000):
        """
        Train the agent for multiple episodes.
        
        Args:
            episodes: Number of training episodes
        """
        print(f"Training RL agent for {episodes} episodes...")
        
        for ep in range(episodes):
            self.train_episode()
            
            if (ep + 1) % 100 == 0:
                print(f"Episode {ep + 1}/{episodes}, Epsilon: {self.epsilon:.4f}, "
                      f"Q-table size: {len(self.q_table)}")
    
    def shuffle(self, deck_size: Optional[int] = None) -> List[int]:
        """
        Perform shuffle using learned policy.
        
        Args:
            deck_size: Ignored, uses initialized deck size
            
        Returns:
            Shuffled permutation
        """
        deck = list(range(self.deck_size))
        
        for _ in range(self.n_swaps):
            state = self._state_features(deck)
            action = self._select_action(state, explore=False)
            i, j = action
            deck[i], deck[j] = deck[j], deck[i]
        
        return deck
    
    def shuffle_many(self, deck_size: int, n_shuffles: int) -> List[List[int]]:
        """
        Perform multiple shuffles using learned policy.
        
        Args:
            deck_size: Number of cards
            n_shuffles: Number of shuffles
            
        Returns:
            List of shuffled permutations
        """
        return [self.shuffle() for _ in range(n_shuffles)]
