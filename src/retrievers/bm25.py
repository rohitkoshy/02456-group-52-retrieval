from scipy.sparse import lil_matrix, vstack
from src.retrievers.tf_idf import TFIDF
import numpy as np

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        self.idf = self.GetInverseDocumentFrequencies(numerator_term=1, denominator_term=0.5)
        self.d_avg = self.GetDocumentLengths(self.index.GetDocuments())
        self.bm25_matrix = self.GetDocumentsBM25Vectors()

    
    def GetDocumentLengths(self, documents: list[dict]):
        document_lengths = {}
        average_document_length = 0
        for document in documents:
            length = len(self.GetPreprocessedDocument(document))
            document_lengths[document] = length
            average_document_length += length
        return average_document_length/len(documents)
    
    def GetDocumentsBM25Vectors(self, documents: list[dict] = None):
        """
        Returns an n_documents x n_terms matrix whose element (i, j) is the bm25 score of the j'th term in the i'th document.
        """
        if documents is None:
            documents = self.index.GetDocuments()

        # Initialize a sparse matrix
        bm25_matrix = lil_matrix((len(documents), self.n_terms), dtype=np.float32)

        for row_index, document in enumerate(documents):
            term_counts = self.GetDocumentTermCounts(document)
            document_length = len(self.GetPreprocessedDocument(document))
            bm25_matrix[row_index, :] = [
                (term_counts[term] * (self.k1 + 1))/(term_counts[term] + self.k1 * (1 - self.b + self.b * document_length / self.d_avg)) * self.idf[term] for term in self.corpus_vocabulary
            ]

        return bm25_matrix.tocsr()   # Convert to CSR format for efficient row slicing

    def EncodeAndAppendUnseenDocumentVectors(self, unseen_documents: list[dict] = None):
        deduplicated_documents = self.index.AddDocuments(unseen_documents) # Added to make base_retriever work

        if not deduplicated_documents:
            return

        unseen_bm25_matrix = self.GetDocumentsBM25Vectors(deduplicated_documents)

        self.bm25_matrix = vstack(
            [self.bm25_matrix, unseen_bm25_matrix],
            format="csr"
        )
        self.n_documents = len(self.index.GetDocuments())
    
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores