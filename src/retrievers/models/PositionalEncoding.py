import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self,  emb_dim, max_len=500):
        super().__init__()
        #max_len = max length of the sentence

        pos_en = torch.zeros(max_len, emb_dim)
        position = torch.arange(max_len).unsqueeze(1).float()
        div = 10000 ** (torch.arange(0, emb_dim, 2).float() / emb_dim)
        pos_en[:, 0::2] = torch.sin(position / div)
        pos_en[:, 1::2] = torch.cos(position / div)
        self.register_buffer('pe', pos_en)
        #Pe is of size (Max_len, D)

    def forward(self, x):                    # (B, N, D)
        '''
        x: (N, D) or (B, N, D)
        Returns x with the positional encoding added, same shape.
        '''
        N = x.size(-2)  # Sequence length, counted from the end
        return x + self.pe[:N]