import torch
from transformers import AutoTokenizer
from src.retrievers.models.encoder import TransformerEncoder

class DPR:
    def __init__(self, cfg):
        self.cfg = cfg      # A hydra/Omegaconf DIctConfig
        self.device = torch.device(cfg.device)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model.tokenizer)
        self.__load_models()
    
    def __load_models(self):
        # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
        model_params = self.cfg.model      # Getting the parameters

        self.query_encoder = TransformerEncoder(vocab_size=self.tokenizer.vocab_size, max_seq_len=model_params.max_seq_len,
                                  n_layers=model_params.n_layers, n_heads=model_params.n_heads, emb_dim=model_params.emb_dim,
                                  feed_forward_dim=model_params.feed_forward_dim, pooling_type=model_params.pooling_type, dropout=model_params.dropout,
                                  padding_idx=self.tokenizer.pad_token_id).to(self.device)
        self.document_encoder = TransformerEncoder(vocab_size=self.tokenizer.vocab_size, max_seq_len=model_params.max_seq_len,
                                  n_layers=model_params.n_layers, n_heads=model_params.n_heads, emb_dim=model_params.emb_dim,
                                  feed_forward_dim=model_params.feed_forward_dim, pooling_type=model_params.pooling_type, 
                                  dropout=model_params.dropout, padding_idx=self.tokenizer.pad_token_id).to(self.device)

        # If the checkpoint is set, load the desired weights
        if self.cfg.model.get('checkpoint_path'):
            ckpt = torch.load(self.cfg.model.checkpoint_path, map_location=self.device)
            self.query_encoder.load_state_dict(ckpt['query_encoder']) 
            self.document_encoder.load_state_dict(ckpt['document_encoder'])

    def GetScore(self, queries, documents):
        '''
        Input is list[str] -> a list of sentences
         
        Output is an encoded version (B, B)
        '''

        tokenids_q = self.tokenizer(queries)
        tokenids_docs = self.tokenizer(documents)

        q_enc_result = self.query_encoder.forward(tokenids_q)
        doc_enc_result = self.document_encoder.forward(tokenids_docs)

        result = doc_enc_result.T @ q_enc_result

        return result

        

