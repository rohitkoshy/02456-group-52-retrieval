import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

class MultiHeadedAttention(nn.Module):
    """A Multi-head attention layer."""
    def __init__(self, num_of_inputs, n_heads, emb_dim, feed_forward_dim, dropout=0.1):
        #TODO: add Initial_weight_values=list[] later
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.feed_forward_dim = feed_forward_dim
        #we need to store weight matrices 
        self.Q_W = torch.Tensor(emb_dim//n_heads, num_of_inputs, n_heads)
        self.K_W = torch.Tensor(emb_dim//n_heads, num_of_inputs, n_heads)
        self.V_W = torch.Tensor(emb_dim//n_heads, num_of_inputs, n_heads)
        self.C_W = torch.Tensor(emb_dim//n_heads, num_of_inputs, n_heads)       #final linear transformation weights - for concatonation
        self.head_outputs = torch.Tensor(emb_dim//n_heads, num_of_inputs, n_heads)      #final output
        self.scaling_factor = sqrt(emb_dim)
        #sizes follow the book example, fig. 12.6

    def forward(self, input, mask=None):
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