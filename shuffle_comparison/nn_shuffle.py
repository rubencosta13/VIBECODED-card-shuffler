"""
Neural Network shuffle wrapper.

Wraps the existing TorchShuffleNet for comparison.
"""
import torch
from typing import List, Optional
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shuffle_nn.torch_model import TorchShuffleNet


class NeuralNetworkShuffle:
    """
    Wrapper for TorchShuffleNet to match interface of other shufflers.
    """
    
    def __init__(
        self,
        deck_size: int = 52,
        noise_dim: int = 128,
        hidden: int = 512,
        n_layers: int = 3,
        model_path: Optional[str] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize neural network shuffler.
        
        Args:
            deck_size: Number of cards
            noise_dim: Dimensionality of noise input
            hidden: Hidden layer size
            n_layers: Number of hidden layers
            model_path: Path to pretrained model (optional)
            seed: Random seed
        """
        self.deck_size = deck_size
        self.noise_dim = noise_dim
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.name = "Neural Network"
        
        # Create model
        self.model = TorchShuffleNet(
            deck_size=deck_size,
            noise_dim=noise_dim,
            hidden=hidden,
            n_layers=n_layers
        ).to(self.device)
        
        # Load pretrained weights if provided
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded model from {model_path}")
        
        self.model.eval()
        
        # Set seed for noise generation
        if seed is not None:
            torch.manual_seed(seed)
    
    def shuffle(self, deck_size: Optional[int] = None) -> List[int]:
        """
        Perform shuffle using neural network.
        
        Args:
            deck_size: Ignored, uses initialized deck size
            
        Returns:
            Shuffled permutation
        """
        with torch.no_grad():
            noise = torch.randn(1, self.noise_dim, device=self.device)
            perm, _ = self.model(noise)
            return perm[0].cpu().tolist()
    
    def shuffle_many(self, deck_size: int, n_shuffles: int) -> List[List[int]]:
        """
        Perform multiple shuffles using neural network.
        
        Args:
            deck_size: Number of cards
            n_shuffles: Number of shuffles
            
        Returns:
            List of shuffled permutations
        """
        with torch.no_grad():
            noise = torch.randn(n_shuffles, self.noise_dim, device=self.device)
            perms, _ = self.model(noise)
            return perms.cpu().tolist()
