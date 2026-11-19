from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
import numpy as np

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        self.idf = self.GetInverseDocumentFrequencies(numerator_term=1, denominator_term=0.5)
        self.bm25_matrix = self.GetDocumentsBM25Vectors()
    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.GetPreprocessedDocument(document))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())
    
    def GetDocumentsBM25Vectors(self):
        """
        Returns an n_documents x n_terms matrix whose element (i, j) is the bm25 score of the j'th term in the i'th document.
        """
        # Initialize a sparse matrix
        bm25_matrix = lil_matrix((self.n_documents, self.n_terms), dtype=np.float32)

        doc_lengths, d_avg = self.GetDocumentLengths()

        for row_index, document in enumerate(self.index.GetDocuments()):
            term_counts = self.GetDocumentTermCounts(document)
            bm25_matrix[row_index, :] = [
                (term_counts[term] * (self.k1 + 1))/(term_counts[term] + self.k1 * (1 - self.b + self.b * doc_lengths[document] / d_avg)) * self.idf[term] for term in self.corpus_vocabulary
            ]

        return bm25_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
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