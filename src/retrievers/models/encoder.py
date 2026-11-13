import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from src.retrievers.models.MultiHeadAttention import MultiHeadedAttention 
from src.retrievers.models.LayerNorm import LayerNorm

class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.model = None
        self.multiHeadModel = MultiHeadedAttention(self.n_heads, self.emb_dim, self.feed_forward_dim)
        self.layerNormModel1 = LayerNorm(self.emb_dim)
        self.layerNormModel2 = LayerNorm(self.emb_dim)
        self.MLP = nn.Sequential(
            nn.Linear(self.emb_dim, self.feed_forward_dim),   
            nn.ReLU(),                              
            nn.Linear(self.feed_forward_dim, self.emb_dim),   
        )

    def pool(self, x):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension 
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        if self.cfg.model.pooling_type == 'cls':
            raise NotImplementedError()
        
        elif self.cfg.model.pooling_type == 'max':
            raise NotImplementedError()
        
        elif self.cfg.model.pooling_type == 'mean':
            raise NotImplementedError()

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Run a forward pass on the model
        Input must be of size (number of inputs, embedding dimension)

        Returns encoded version of inputs
        """

        # X ← X + MhSa[X]
        # X ← LayerNorm[X]
        # xn ← xn + mlp[xn] ∀ n ∈ {1, . . . , N}
        # X ← LayerNorm[X]

        x = x + self.multiHeadModel.forward(x)
        x = self.layerNormModel1.forward(x)
        # x is of size (B, N, D)
        # The way nn.Linear works is that it treats first dimension as a number of samples, and others as inputs
        # Hence, the parallelismy is already accounted for
        x = x + self.MLP(x)
        x = self.layerNormModel2.forward(x)

        # returns size of (N, D) or (B, N, D)
        return(x)
