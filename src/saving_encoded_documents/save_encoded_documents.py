import torch
import os

@torch.no_grad()
def save_encoded_documents(dpr, checkpoint_path, save_dir='outputs/dpr/encoded_documents', batch_size=256):

    dpr.document_encoder.eval()                      # turn off dropout

    documents = dpr.index.GetDocuments()     
    texts = [d.GetText() for d in documents]
    ids = [d.GetId() for d in documents]

    encoded_documents = []
    for i in range(0, len(texts), batch_size):
        # we need to tokenise the documents first
        tok = dpr.tokenizer(texts[i:i+batch_size], padding='max_length', truncation=True,
                            max_length=dpr.max_seq_len, return_tensors='pt')['input_ids'].to(dpr.device)
    
        encoded_documents.append(dpr.document_encoder.forward(tok)
                          .cpu())           # copying results to ram
    encoded_documents = torch.cat(encoded_documents) 

    os.makedirs(save_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(checkpoint_path))[0]   # extracting_model_name
    file = os.path.join(save_dir, f'encoded_documents_{name}.pt')
    torch.save({'encoded_documents': encoded_documents, 
                'document_ids': ids, 
                'dataset': dpr.cfg.dataset.name ,
                'checkpoint': checkpoint_path
                }, file)
    print(f'Saved {len(ids)} document embeddings to {file}')
    return file