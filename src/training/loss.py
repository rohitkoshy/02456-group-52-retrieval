import torch
import torch.nn as nn


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, queries: torch.tensor, documents: torch.tensor, normalise=False, temperature=None):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between the query 

        Returns: A 1d torch tensor 
        """

        if normalise is True:
            queries = nn.functional.normalize(queries, dim=-1)
            documents = nn.functional.normalize(documents, dim=-1)

        scores = queries @ documents.T

        if temperature is not None:
            scores = scores / temperature

        # Since our cross entropy would do the probability of current q-d with all q-d in a batch, we would need
        # labels of all queries-ducments in a batch
        #adidtionaly, device is used to make it also work on gpu
        labels = torch.arange(queries.size(0), device=queries.device)

        #outputs how many times a model picked its own document for a query (in a batch)
        correctly_chosen_documents = (scores.argmax(dim=1) == labels).sum().item() 
        cross_entropy_result = nn.functional.cross_entropy(scores, labels) 

        return cross_entropy_result, correctly_chosen_documents