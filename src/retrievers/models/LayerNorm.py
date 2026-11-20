import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

class LayerNorm(nn.Module):
    ''' A normalising layer (Based on equation 11.7, 11.8 and 11.9 section 11.4 book) 
    It normalizes each token's embedding over it's D dimensions
    '''
    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(emb_dim))   # learned scale
        self.delta = nn.Parameter(torch.zeros(emb_dim))  # learned offset
        self.eps = eps

    def forward(self, input):  
        # the function assumes the input of size (N, D)
        m = input.mean(dim=-1, keepdim=True)                         
        s = input.var(dim=-1, keepdim=True, unbiased=False).sqrt() 
        #return (N, D)
        return self.gamma * (input - m) / (s + self.eps) + self.delta