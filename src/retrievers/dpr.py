import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from src.retrievers.models.encoder import TransformerEncoder
from src.retrievers.base_retriever import Retriever

class DPR(Retriever):
    def __init__(self, cfg, documents, index_path=None):
        super().__init__(documents, index_path) 
        self.cfg = cfg      # A hydra/Omegaconf DIctConfig
        self.device = torch.device(cfg.device)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model.tokenizer)
        self.max_seq_len = cfg.model.max_seq_len
        self.cached_doc_embeddings = None
        self.__load_models()
    
    def __load_models(self):
        # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
        model_params = self.cfg.model       # Getting the parameters
        ckpt = None
        checkpoint_path = self.cfg.model.get('checkpoint_path')

        # Load weight dimensions and config from the checkpoint file, if it exists 
        if checkpoint_path:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            saved_config = ckpt.get('config')
            if saved_config is not None and 'model' in saved_config:
                model_params = OmegaConf.create(saved_config['model'])
                self.max_seq_len = model_params.max_seq_len
                if model_params.tokenizer != self.cfg.model.tokenizer:
                    self.tokenizer = AutoTokenizer.from_pretrained(model_params.tokenizer)
                print(f'Using architecture stored in {checkpoint_path}: '
                      f'emb_dim={model_params.emb_dim}, ff={model_params.feed_forward_dim}, '
                      f'pooling={model_params.pooling_type}, max_seq_len={model_params.max_seq_len}')
            else:
                print(f'{checkpoint_path} has no saved config, using config/model settings')
        


        self.query_encoder = TransformerEncoder(vocab_size=self.tokenizer.vocab_size, max_seq_len=model_params.max_seq_len,
                                  n_layers=model_params.n_layers, n_heads=model_params.n_heads, emb_dim=model_params.emb_dim,
                                  feed_forward_dim=model_params.feed_forward_dim, pooling_type=model_params.pooling_type, dropout=model_params.dropout,
                                  padding_idx=self.tokenizer.pad_token_id).to(self.device)
        self.document_encoder = TransformerEncoder(vocab_size=self.tokenizer.vocab_size, max_seq_len=model_params.max_seq_len,
                                  n_layers=model_params.n_layers, n_heads=model_params.n_heads, emb_dim=model_params.emb_dim,
                                  feed_forward_dim=model_params.feed_forward_dim, pooling_type=model_params.pooling_type, 
                                  dropout=model_params.dropout, padding_idx=self.tokenizer.pad_token_id).to(self.device)

        # For saving the weights 
        if ckpt is not None:
            self.query_encoder.load_state_dict(ckpt['query_encoder']) 
            self.document_encoder.load_state_dict(ckpt['document_encoder'])

    def LoadEncodedDocuments(self, path):
        file = torch.load(path, map_location=self.device)
        # This step and the next is done in case the order of docs in file and index differ
        doc_id_to_row = {doc_id: i for i, doc_id in enumerate(file['document_ids'])}
        rows_in_index_order = [doc_id_to_row[d.GetId()] for d in self.index.GetDocuments()]
        self.cached_doc_embeddings = file['encoded_documents'][rows_in_index_order]

    def CalculateScores(self, queries,batch_size=256, normalise=True, n_chunks = 10):
        '''
        Input is list[str] -> a list of queries
         
        Output is a score of queries against all documents (Q, D)

        The way it would work is that we would Calculate the score against queries and ALL documents.

        '''

        tokenids_q = self.tokenizer(queries, padding='max_length', truncation=True,
            max_length=self.max_seq_len, return_tensors='pt')['input_ids'].to(self.device)

        # GPU will likely not handle ALL documents and queries in parallel.. we need to put them in batches
        q_enc_partial_results = []

        # We additionally remove gradient tracking and dropout
        self.query_encoder.eval()

        with torch.no_grad():
            for i in range(0, len(tokenids_q), batch_size):
                q_enc_partial_results.append(self.query_encoder.forward(tokenids_q[i:i+batch_size]))

        q_enc_result = torch.cat(q_enc_partial_results)  

        if self.cached_doc_embeddings is not None:
            doc_enc_result = self.cached_doc_embeddings
        else:
            all_documents_str = [doc.GetText() for doc in self.index.GetDocuments()]
            
            tokenids_docs = self.tokenizer(all_documents_str, padding='max_length', truncation=True,
                max_length=self.max_seq_len, return_tensors='pt')['input_ids'].to(self.device)
            
            doc_enc_partial_results = []
            
            self.document_encoder.eval()

            with torch.no_grad():
                for i in range(0, len(tokenids_docs), batch_size):
                    doc_enc_partial_results.append(self.document_encoder.forward(tokenids_docs[i:i+batch_size]))
            
            doc_enc_result = torch.cat(doc_enc_partial_results) 

        # Be default, enable cosine similarity (normalisation added)
        # With cosine similarity we take into consideration the angle bewteen the vectors, rather than their magnitude
        if normalise:
            q_enc_result   = torch.nn.functional.normalize(q_enc_result, dim=-1)
            doc_enc_result = torch.nn.functional.normalize(doc_enc_result, dim=-1)

        # This is by default, but in case dataset is too large, it is split into chunks
        # result = q_enc_result @ doc_enc_result.T 

        result = torch.empty(q_enc_result.size(0), doc_enc_result.size(0))

        q_start = 0
        for q_chunk in torch.chunk(q_enc_result, n_chunks):
            d_start = 0
            for d_chunk in torch.chunk(doc_enc_result, n_chunks):
                q_end = q_start + q_chunk.size(0)
                d_end = d_start + d_chunk.size(0)
                result[q_start:q_end, d_start:d_end] = (q_chunk @ d_chunk.T).cpu()
                d_start = d_end
            q_start += q_chunk.size(0)

        result = result.numpy() # Specifically for Lookup to work

        return result

        

