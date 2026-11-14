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

    def pool(self, x):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension 
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        if self.pooling_type == 'cls':
            #CLS (Classify token) - a special token used in NLP and Ml podels.
            #It is a single token thta represents the entier input sequence or sentence
            #and is placed at the beginnign of the input

            #Here, I supose, we replace each sentence (N,D) with CLS, so the result is (1,D)
            #Over the batch, we get (B,D)

            #We simply return an output vector at position 0 for each sentence
            return x[:, 0, :]
        
        elif self.pooling_type == 'max':
            # Transforms the sentence into a single token,
            # by taking the max value from the embedding dimensions of each token
            return x.max(dim=1).values
        
        elif self.pooling_type == 'mean':
            # Transforms the sentence into a single token, by averaging the embeddign dimension of each token
            return x.mean(dim=1)

    def forward(self, token_ids: torch.tensor, mask=None) -> torch.tensor:
        """
        Inputs are token ids

        Runs:
        Token IDs -> Token embedding -> Positional embedding -> [Encoder blocks] x n_layers -> Pooling

        Returns a matrix of size (B, D)
        """

        x = self.tok_emb.forward(token_ids)
        x = self.pos_enc.forward(x)

        for block in self.blocks:
            x = block.forward(x)

        x = self.pool(x)
        

        return(x)
