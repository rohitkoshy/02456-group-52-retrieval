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
        self.head_query_dimension = emb_dim // n_heads

        #we need to store weight matrices 
        #Weights need to be stored as nn.Lienar - already has weights, also already tracks them for backpropagation
        #also, we can simply stack them together form the start - no need to divide it into D/H x D and then by number_of_heads
        self.W_q = nn.Linear(emb_dim, emb_dim)
        self.W_k = nn.Linear(emb_dim, emb_dim)
        self.W_v = nn.Linear(emb_dim, emb_dim)
        self.W_c = nn.Linear(emb_dim, emb_dim)      #final linear transformation weights - for concatonation
        #normally the scaling factor is the dimension of the query, but since it is applied to each head seperately
        #we divide it by the number of heads
        self.scaling_factor = sqrt(emb_dim//n_heads)   
        #sizes follow the book example, fig. 12.6

        self.dropout = nn.Dropout(dropout)

    def forward(self, input, mask=None):
        '''
        Input should be of shape (N, D)
        '''

        def Attention(V, Q, K, mask=None):
            '''
            Performs attention mechanism (eq. 12.11 book) simoltenously on all heads
            '''
            softmax_class = nn.Softmax(dim=2)
            matrix_mult = Q @ K.transpose(1, 2)/self.scaling_factor
            if mask is not None:
                matrix_mult = mask + matrix_mult
            result = softmax_class(matrix_mult)
            # In case dropout is initiated
            result = self.dropout(result)

            # Important! We do softmax_result @ V and not V @ softmax_result @ V like in the book, because we
            # started with assumption that input is of size (N, D), and it cascaded here ->
            # softmax_result is (N, N) and V is (H, N, D/H)
            return result @ V

        def split_heads(t):  
            '''
            Function that takes as input matrix of size (N, D) 
            and transforms it into matrix of size (H, N, D/H)
            '''
            heads = []
            for h in range(self.n_heads):
                start = h * self.head_query_dimension
                end = start + self.head_query_dimension
                heads.append(t[:, start:end])
            return torch.stack(heads, dim=0)

        #1) Doing the linear projection - essentially creating our Q, K and V matrices
        Q_all = input @ self.W_q.weight.T + self.W_q.bias 
        K_all = input @ self.W_k.weight.T + self.W_k.bias
        V_all = input @ self.W_v.weight.T + self.W_v.bias 

        # Cut each into H heads of size D/H
        Q = split_heads(Q_all)  # (H, N, D/H)
        K = split_heads(K_all)
        V = split_heads(V_all)

        #2) Apply attention mechanism - simoltenously on all of the heads
        # Head outputs is of size (H, N, D/H)
        head_outputs = Attention(V, Q, K, mask)

        #3) Concatonate the results
        #We change a set of Self attention sub results of size (H, N, D/H) into 
        #A concatonated result of size (D , N)
        torch.cat((head_outputs.transpose(1,2)), 0)

        #4) Multiply by the final linear transformation weights
        # ( (D, D) @ (D, N)  ) -> (D, N) -> transpose -> (N, D)
        # A bias was changed from (D) to (D,1)
        head_outputs = ((self.W_c.weight @ head_outputs) + self.W_c.bias[:, None]).transpose(0,1) 
        return head_outputs