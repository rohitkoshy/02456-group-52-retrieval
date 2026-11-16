import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from src.retrievers.models.Embedding import TokenEmbedding 
from src.retrievers.models.PositionalEncoding import PositionalEncoding
from src.retrievers.models.EncoderBlock import EncoderBlock

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, max_seq_len, n_layers, n_heads, emb_dim, 
                 feed_forward_dim, pooling_type='cls', dropout=0.1, padding_idx=0):
        super().__init__()
        self.pooling_type = pooling_type
        self.tok_emb = TokenEmbedding(vocab_size, emb_dim, padding_idx)
        self.pos_enc = PositionalEncoding(emb_dim, max_seq_len)
        self.blocks = nn.ModuleList([EncoderBlock(n_heads, emb_dim, feed_forward_dim, dropout)
                                     for _ in range(n_layers)])
        self.padding_idx = padding_idx

    def pool(self, x, pad):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension 
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        if self.pooling_type == 'cls':
            #CLS (Classify token) - a special token used in NLP and Ml podels.
            #It is a single token thta represents the entier input sequence or sentence
            #and is placed at the beginnign of the input

            #Here, I supose, we replace each sentence (N,D) with CLS, so the result is (1,D)
            #Over the batch, we get (B,N,D)

            #We simply return an output vector at position 0 for each sentence
            # x is of size (B, N, D)
            return x[:, 0, :]
        
        elif self.pooling_type == 'max':
            # Transforms the sentence into a single token,
            # by taking the max value from the embedding dimensions of each token

            # We add -inf (mask) to each padded value, so that it is not included in calculations
            mask = torch.where(pad, float('-inf'), 0.0)[..., None] 
            x = x + mask
            return x.max(dim=1).values
        
        elif self.pooling_type == 'mean':
            # Transforms the sentence into a single token, by averaging the embeddign dimension of each token

            # To make sure padded (masked) tokens are not inlcuded, we multiply them by zero
            # And we not include them when calcualting the mean
            mask = torch.where(pad, 0.0, 1.0)[..., None]
            x = x * mask
            return x.sum(dim=1) / mask.sum(dim=1).clamp(min=1)     # clamp guard againts dividing by zero for all padding row

    def forward(self, token_ids: torch.tensor, mask=None) -> torch.tensor:
        """
        Inputs are token ids

        Runs:
        Token IDs -> Token embedding -> Positional embedding -> [Encoder blocks] x n_layers -> Pooling

        Returns a matrix of size (B, D)
        """

        # By default, we will mask all padded words from Tokenizer
        if mask is None:
            mask = torch.where(token_ids == self.padding_idx, float('-inf'), 0.0)
            mask = mask[:, None, None, :] #It is to broadcast the result to Attention in MHA
            # It will break if in Attention, the dimension is not (B, H, N, N) !
        pad = token_ids == self.padding_idx            # (B, N) bool, returns true for each padded word


        x = self.tok_emb.forward(token_ids)
        x = self.pos_enc.forward(x)

        for block in self.blocks:
            x = block.forward(x, mask)

        x = self.pool(x, pad)
        

        return(x)
