from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix, vstack
from collections import Counter
import re # For regex

class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.corpus_vocabulary = self.GetCorpusVocabulary() # This is only based on the train documents
        self.n_documents = len(self.index.GetDocuments())
        self.n_terms = len(self.corpus_vocabulary)

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.idf = self.GetInverseDocumentFrequencies()
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted characters from text and lowercase
        """
        # We don't need to use explicit stopwords for TF IDF because by definition it will give a lower score for common words
        # Lowercasing and splitting out words that only contain a-z, 0-9 after removing apostrophes (TODO: We might want to lemmatize in the future, based on results)
        text = text.lower() # First lowercasing
        text = re.sub(r"['’]", "", text) # Removing apostrophes
        return re.findall(r"[a-z0-9]+", text.lower())

    def GetPreprocessedDocument(self, document: Document) -> list[str]:
        """
        Returns preprocessed list from a document.
        """
        return self.PreprocessText(document.GetText())
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        # Use map function for more efficient processing
        processed_texts = map(lambda doc: set(self.GetPreprocessedDocument(doc)), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts)
        return corpus_vocabulary

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """

        # Efficient approach would be to get the set of document vocabs and update the counter with unique word counts for every document
        document_frequencies = Counter()
        for document in self.index.GetDocuments():
            document_frequencies.update(set(self.GetPreprocessedDocument(document)))

        return document_frequencies
       
    def GetInverseDocumentFrequencies(self, numerator_term: int = 0, denominator_term: float = 0) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        return {
            term: np.log(
                (self.n_documents + numerator_term) / (document_frequency + denominator_term)
            ) for term, document_frequency in self.GetDocumentFrequencies().items()
        }
    
    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        return Counter(self.GetPreprocessedDocument(document))

    def GetDocumentsTFIDFVectors(self, documents: list[dict] = None):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        if documents is None:
            documents = self.index.GetDocuments()

        # Initialize a sparse matrix
        tfidf_matrix = lil_matrix((len(documents), self.n_terms), dtype=np.float32)

        for row_index, document in enumerate(documents):
            term_counts = self.GetDocumentTermCounts(document)
            max_count = max(term_counts.values(), default=1)
            tfidf_matrix[row_index, :] = [
                (term_counts[term]/max_count) * self.idf[term] for term in self.corpus_vocabulary
            ]
        
        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        # initializing empty matrix
        query_vector = lil_matrix((len(queries), self.n_terms), dtype=np.float32)

        for row_index, query in enumerate(queries):
            query_elements = self.PreprocessText(query)
            query_element_counts = Counter(query_elements) # Precomputed counts per step
            query_vector[row_index, :] = [
                query_element_counts[term] for term in self.corpus_vocabulary
            ]   

        return query_vector.tocsr()

    def EncodeAndAppendUnseenDocumentVectors(self, unseen_documents: list[dict] = None):
        deduplicated_documents = self.index.AddDocuments(unseen_documents) # Added to make base_retriever work

        if not deduplicated_documents:
            return

        unseen_tfidf_matrix = self.GetDocumentsTFIDFVectors(deduplicated_documents)

        self.tfidf_matrix = vstack(
            [self.tfidf_matrix, unseen_tfidf_matrix],
            format="csr"
        )
        self.n_documents = len(self.index.GetDocuments())

    #@time_func
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores
    