import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from src.retrievers.models.MultiHeadAttention import MultiHeadedAttention 
from src.retrievers.models.LayerNorm import LayerNorm

class EncoderBlock(nn.Module):
    def __init__(self, n_heads: int, emb_dim: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__() 
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.feed_forward_dim = feed_forward_dim
        self.dropout = dropout
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.model = None
        self.multiHeadModel = MultiHeadedAttention(self.n_heads, self.emb_dim, self.feed_forward_dim, self.dropout)
        self.layerNormModel1 = LayerNorm(self.emb_dim)
        self.layerNormModel2 = LayerNorm(self.emb_dim)
        self.MLP = nn.Sequential(
            nn.Linear(self.emb_dim, self.feed_forward_dim),   
            nn.ReLU(),                              
            nn.Linear(self.feed_forward_dim, self.emb_dim),   
        )


    def forward(self, x: torch.tensor, mask=None) -> torch.tensor:
        """
        Run a forward pass on the model
        Input must be of size (number of inputs, embedding dimension)

        Returns encoded version of inputs
        """
        
        # X ← X + MhSa[X]
        # X ← LayerNorm[X]
        # xn ← xn + mlp[xn] ∀ n ∈ {1, . . . , N}
        # X ← LayerNorm[X]

        x = x + self.multiHeadModel.forward(x, mask)
        x = self.layerNormModel1.forward(x)
        # x is of size (B, N, D)
        # The way nn.Linear works is that it treats first dimension as a number of samples, and others as inputs
        # Hence, the parallelismy is already accounted for
        x = x + self.MLP(x)
        x = self.layerNormModel2.forward(x)

        # returns size of (N, D) or (B, N, D)
        return(x)