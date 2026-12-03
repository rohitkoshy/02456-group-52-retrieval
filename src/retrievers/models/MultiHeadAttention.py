import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

class MultiHeadedAttention(nn.Module):
    """A Multi-head attention layer."""
    def __init__(self, n_heads, emb_dim, dropout=0.1):
        #Note: n_of_inputs is not used
        super().__init__()
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.head_query_dimension = emb_dim // n_heads
        self.store_attn = False # Used for the attention map visualization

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
        Input would be of shape (B, N, D) -> (batch, inputs (tokens) per 1 sentence in a batch, dimension)
        Originally, it only supported input of shape (N, D)
        '''

        def Attention(V, Q, K, mask=None):
            '''
            Performs attention mechanism (eq. 12.11 book) simoltenously on all heads
            '''
            softmax_class = nn.Softmax(dim=-1)
            #Batch update: transpose directly knows to affect N and D/H dimensions from (B, H, N, D/H)       
            matrix_mult = Q @ K.transpose(-2, -1)/self.scaling_factor       # (B, H, N, N)
            if mask is not None:
                matrix_mult = mask + matrix_mult
            result = softmax_class(matrix_mult)
            if self.store_attn:
                self.last_attn = result.detach().cpu()   # (B, H, N, N)
            # In case dropout is initiated
            result = self.dropout(result)

            # Important! We do softmax_result @ V and not V @ softmax_result @ V like in the book, because we
            # started with assumption that input is of size (N, D), and it cascaded here ->
            # softmax_result is (N, N) and V is (H, N, D/H)

            # Batch update: softmax_result is (B, N, N) and V is (B, H, N, D/H)
            return result @ V

        def split_heads(t):  
            '''
            Batch update:
            Function that takes as input matrix of size (B, N, D) 
            and transforms it into matrix of size (B, H, N, D/H) 

            Originally:
            Function that takes as input matrix of size (N, D) 
            and transforms it into matrix of size (H, N, D/H)
            '''
            heads = []
            for h in range(self.n_heads):
                start = h * self.head_query_dimension
                end = start + self.head_query_dimension
                heads.append(t[..., start:end])
            return torch.stack(heads, dim=-3)

        #1) Doing the linear projection - essentially creating our Q, K and V matrices
        # Batch update: Should support (B, N, D) multiplication
        Q_all = input @ self.W_q.weight.T + self.W_q.bias 
        K_all = input @ self.W_k.weight.T + self.W_k.bias
        V_all = input @ self.W_v.weight.T + self.W_v.bias 

        # Cut each into H heads of size D/H
        # Batch update result: (B, H, N, D/H) . In normal acase (all inputs at once), we would have (H, N, D/H)
        Q = split_heads(Q_all)
        K = split_heads(K_all)
        V = split_heads(V_all)

        #2) Apply attention mechanism - simoltenously on all of the heads
        # Batch update: and simoltenously on all batches
        # Head outputs is of size (H, N, D/H)
        #Batch update: Head outputs is of size (B, H, N, D/H)
        head_outputs = Attention(V, Q, K, mask)

        #3) Concatonate the results
        #Originally:
        #We change a set of Self attention sub results of size (H, N, D/H) into 
        #A concatonated result of size (D , N)
        #Batch update:
        #We change a set of Self attention sub results of size (B, H, N, D/H) into 
        #A concatonated result of size (B, D , N)
        #For that to work, we split the tensor into a list of tensors alongside head dimension,a dn the concatonate it
        head_outputs = torch.cat(torch.unbind(head_outputs.transpose(-2, -1), dim=-3), dim=-2)

        #4) Original: Multiply by the final linear transformation weights
        # ( (D, D) @ (D, N)  ) -> (D, N) -> transpose -> (N, D)
        # A bias was changed from (D) to (D,1)

        #Batch update: Multiply by the final linear transformation weights
        # ( (D, D) @ (B, D, N)  ) -> (B, D, N) -> transpose over D and N -> (B, N, D)
        # A bias was changed from (D) to (1, D,1)
        # And weights were changed from (D,D) to (1,D,D)
        head_outputs = ((self.W_c.weight @ head_outputs) + self.W_c.bias[:, None]).transpose(-2,-1) 
        return head_outputs