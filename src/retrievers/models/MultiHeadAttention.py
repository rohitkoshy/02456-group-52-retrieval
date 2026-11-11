import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

class MultiHeadedAttention(nn.Module):
    """A Multi-head attention layer."""
    def __init__(self, num_of_inputs, n_heads, emb_dim, feed_forward_dim, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.feed_forward_dim = feed_forward_dim

        #we need to store weight matrices 
        #Weights need to be stored as nn.Lienar - otherwise training wouldn't work
        #also, we can simply stack them together form the start - no need to divide it into D/H x D and then by number_of_heads
        self.W_q = nn.Linear(emb_dim, emb_dim)
        self.W_k = nn.Linear(emb_dim, emb_dim)
        self.W_v = nn.Linear(emb_dim, emb_dim)
        self.W_c = nn.Linear(emb_dim, emb_dim)      #final linear transformation weights - for concatonation
        self.head_outputs = torch.Tensor(emb_dim//n_heads, num_of_inputs, n_heads)      #final output
        self.scaling_factor = sqrt(emb_dim)
        #sizes follow the book example, fig. 12.6

        self.dropout = nn.Dropout(dropout)

    def forward(self, input, mask=None):
        N, D = input.shape

        def Attention(V, Q, K):
            softmax_class = nn.Softmax(dim=2)
            return torch.mm(V,softmax_class(torch.mm(torch.transpose(K,0,1), Q))//self.scaling_factor)

        for head in range(self.n_heads):
            # 1) Update the weigths
            Q_W = torch.mm(Q_W[:,:, head],input)
            K_W = torch.mm(K_W[:,:, head],input)
            V_W = torch.mm(V_W[:,:, head],input)

            # 2) Apply attention on all the projected vectors in batch. 
            self.head_outputs[:,:, head] = Attention(V_W, Q_W, K_W)
            self.head_outputs[:,:, head] = torch.transpose(self.head_outputs[:,:, head],0,1,0)
            

        # 3) Final concatonation and applying linear transformation
        self.head_outputs = torch.transpose(self.head_outputs[:,:,:],0,0,1)
        return torch.mm(self.head_outputs, self.C_W )