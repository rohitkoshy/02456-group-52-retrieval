import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from src.retrievers.models.MultiHeadAttention import MultiHeadedAttention 

class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, learned_scale, offset):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim =    emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.learned_scale = learned_scale
        self.offset = offset
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.model = None
        self.multiHeadModel = MultiHeadedAttention(self.n_heads, self.emb_dim, self.feed_forward_dim)
        self.MLP = nn.Sequential(
            nn.Linear(self.emb_dim, self.feed_forward_dim),   
            nn.ReLU(),                              
            nn.Linear(self.feed_forward_dim, self.emb_dim),   
        )

    def layer_norm(X, learned_scale, offset, eps=1e-5):
        # we assume dimensions X: (D, N), gamma and delta: (D,)
        m = X.mean(dim=0, keepdim=True)                          
        s = X.var(dim=0, keepdim=True, unbiased=False).sqrt()     
        return learned_scale[:, None] * (X - m) / (s + eps) + offset[:, None]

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
        """

        # X ← X + MhSa[X]
        # X ← LayerNorm[X]
        # xn ← xn + mlp[xn] ∀ n ∈ {1, . . . , N}
        # X ← LayerNorm[X],

        self.multiHeadModel.forward(x)
        self.layer_norm(x, self.learned_scale, self.offset)
        self.MLP(x)
        self.layer_norm(x, self.learned_scale, self.offset)
        return(x)
