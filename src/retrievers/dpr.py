import torch
from src.retrievers.models.encoder import TransformerEncoder

class DPR:
    def __init__(self, cfg):
        self.cfg = cfg      # A hydra/Omegaconf DIctConfig
        self.__load_models()
    
    def __load_models(self):
        # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
        model_params = self.cfg.model      # Getting the parameters

        self.query_encoder = TransformerEncoder(n_layers=model_params.n_layers, n_heads=model_params.n_heads, emb_dim=model_params.emb_dim,
                                  hidden_dim=model_params.hidden_dim, feed_forward_dim=model_params.feed_forward_dim,
                                  pooling_type=model_params.pooling_type).to(self.device)
        self.document_encoder = TransformerEncoder(n_layers=model_params.n_layers, n_heads=model_params.n_heads, emb_dim=model_params.emb_dim,
                                  hidden_dim=model_params.hidden_dim, feed_forward_dim=model_params.feed_forward_dim,
                                  pooling_type=model_params.pooling_type).to(self.device)

        # If the checkpoint is set, load the desired weights
        if self.cfg.model.get('checkpoint_path'):
            ckpt = torch.load(self.cfg.model.checkpoint_path, map_location=self.device)
            self.query_encoder.load_state_dict(ckpt['query_encoder']) 
            self.document_encoder.load_state_dict(ckpt['document_encoder'])

    

        

