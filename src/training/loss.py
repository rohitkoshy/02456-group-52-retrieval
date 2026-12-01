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

        # The matching pairs
        positive_scores = scores.diagonal()
        log_denominator = torch.logsumexp(scores, dim=1)

        # -ln(exp(a) / sum exp(b)) = -(a - ln sum exp(b))
        per_query_loss = -(positive_scores - log_denominator)

        # take a mean out of the batch
        cross_entropy_result = per_query_loss.mean()

        #outputs how many times a model picked its own document for a query (in a batch)
        labels = torch.arange(queries.size(0), device=queries.device)
        correctly_chosen_documents = (scores.argmax(dim=1) == labels).sum().item() 

        return cross_entropy_result, correctly_chosen_documents