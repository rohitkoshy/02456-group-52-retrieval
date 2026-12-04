import os
import random
import hydra
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from src.retrievers.models.encoder import TransformerEncoder
from src.data_utils.corpus import Corpus

@hydra.main(config_path='../../config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    checkpoint = torch.load(cfg.model.checkpoint_path, map_location='cpu', weights_only=False)
    model = checkpoint['config']['model']
    tokenizer = AutoTokenizer.from_pretrained(model['tokenizer'])

    out_dir = 'outputs/attention_maps'
    os.makedirs(out_dir, exist_ok=True)

    def load_encoder(encoder_name=None):
        encoder = TransformerEncoder(
            vocab_size=tokenizer.vocab_size, max_seq_len=model['max_seq_len'],
            n_layers=model['n_layers'], n_heads=model['n_heads'], emb_dim=model['emb_dim'],
            feed_forward_dim=model['feed_forward_dim'], pooling_type=model['pooling_type'],
            dropout=model['dropout'], padding_idx=tokenizer.pad_token_id,
        )
        if encoder_name is not None:
            encoder.load_state_dict(checkpoint[encoder_name])
        encoder.eval()  # turns dropout off
        for block in encoder.blocks:
            block.multiHeadModel.store_attn = True # store attention
        return encoder

    def fetch_attention(encoder, text):
        token_ids = tokenizer(text, return_tensors='pt', truncation=True,
                                max_length=model['max_seq_len'])['input_ids']
        with torch.no_grad():
            encoder(token_ids)
        attention = [block.multiHeadModel.last_attn[0] for block in encoder.blocks]   # n_layers × (H, N, N)
        tokens = tokenizer.convert_ids_to_tokens(token_ids[0])
        return attention, tokens

    def plot_attention(attention_per_layer, tokens, file_name):
        num_layers = len(attention_per_layer)
        num_heads = attention_per_layer[0].shape[0]
        num_tokens = len(tokens)
        subplot_size = 2.5

        figure, subplot_grid = plt.subplots(num_layers, num_heads,figsize=(subplot_size * num_heads, subplot_size * num_layers),squeeze=False)

        for layer_index in range(num_layers):
            for head_index in range(num_heads):
                heatmap = attention_per_layer[layer_index][head_index]  # (num_tokens, num_tokens)
                subplot = subplot_grid[layer_index, head_index]

                subplot.imshow(heatmap, cmap='viridis', vmin=0, vmax=1)
                subplot.set_xticks(range(num_tokens), tokens, rotation=90, fontsize=5)
                subplot.set_yticks(range(num_tokens), tokens, fontsize=5)
                subplot.set_title(f'Layer {layer_index + 1}, head {head_index + 1}', fontsize=7)

        plt.tight_layout()
        plt.savefig(f'{out_dir}/{file_name}.png', dpi=200)
        plt.close(figure)

    q_enc = load_encoder('query_encoder')
    untrained_enc = load_encoder() # random weights, as a baseline

    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    validation = corpus.val # unseen during training

    random.seed(2)
    for n, index in enumerate(random.sample(range(validation.num_rows), 3)):
        query = validation[index]['question']
        print(f'Query: {query}')

        runs = {
            f'ex{n}_query_trained':   (q_enc, query),
            f'ex{n}_query_untrained': (untrained_enc, query),
        }
        for name, (encoder, text) in runs.items():
            attention, tokens = fetch_attention(encoder, text)
            plot_attention(attention, tokens, name)


if __name__ == '__main__':
    main()