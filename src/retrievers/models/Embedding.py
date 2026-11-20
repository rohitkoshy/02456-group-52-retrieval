import torch
import torch.nn as nn
import torch.nn.functional as F

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, emb_dim, padding_idx=0):
        super().__init__()

        #The padding: it is here because sentences can have different lengths. The IDs of non existent tokens are then set to 0 by default

        #self.W_e = nn.Linear(emb_dim, vocab_size,bias=False)
        #The above doesn't work with array indexing

        # 0.02 is the standard from Bert - as initializer range
        self.W_e = nn.Parameter(torch.randn(vocab_size, emb_dim) * 0.02)

        self.vocab_size = vocab_size
        self.padding_idx = padding_idx

    def forward(self, token_ids):
        '''
        Input is integer token ids, shape (N,) or (B, N)

        Outputs (N, D), or (B, N, D) where N is the number of tokens and D is embedding
        '''
        #First, we create a N by V matrix - so that each of token has their one one hot vector
        #T = F.one_hot(token_ids, num_classes=self.vocab_size).float() # we also transform token ids integers into float for later computation

        # T[..., self.padding_idx] = 0  # padding

        # Multiply by the embedding weights
        #X = T @ self.W_e.weight
        
        #The part above is correct (and also done the same way the book does it), but too much computation
        # Instead, we can do integer array indexing. It produces teh same result, and avoid matrix multiplication
        T = self.W_e[token_ids] 

        # The embeddings of padding tokens are set to 0
        if self.padding_idx is not None:
            X = T * (token_ids != self.padding_idx).unsqueeze(-1)

        return X