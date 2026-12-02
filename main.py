import hydra
import torch
from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from src.retrievers.dpr import DPR
from src.training.trainer import Trainer
from transformers import AutoTokenizer
from src.training.QueryDocDataset import QueryDocDataset
from src.saving_encoded_documents.save_encoded_documents import save_encoded_documents

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')

    if cfg.retriever.method != 'dpr-save-encoded-documents':
        ### Prepare queries
        squad_split = 0.8 # 80-20 split on train to get test from it

        if(corpus.test):
            test_rows = corpus.test
            train_rows = corpus.train
        else:
            test_start = int(corpus.train.num_rows * squad_split)
            test_rows = corpus.train.select(range(test_start, corpus.train.num_rows))
            train_rows = corpus.train.select(range(0, test_start))


        train_queries = [Query(train_rows['question'][idx],
                            id=train_rows['query_id'][idx],
                            relevant_document_ids=corpus.relevant_ids[train_rows['query_id'][idx]]
                            )
                        for idx in range(train_rows.num_rows)
                    ]
        test_queries =  [Query(test_rows['question'][idx],
                            id=test_rows['query_id'][idx],
                            relevant_document_ids=corpus.relevant_ids[test_rows['query_id'][idx]]
                            )
                        for idx in range(test_rows.num_rows)
                    ]
        val_queries =   [Query(corpus.val['question'][idx],
                        id=corpus.val['query_id'][idx],
                        relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                        )
                        for idx in range(corpus.val.num_rows)
                    ]

    match cfg.retriever.method:
        case 'tf_idf':

            ### Initialize TF-IDF class
            tf_idf = TFIDF(documents=train_rows)
            tf_idf.EncodeAndAppendUnseenDocumentVectors(corpus.val)
            tf_idf.EncodeAndAppendUnseenDocumentVectors(test_rows)

            ### Retrieve top-k relevant queries
            tfidf_train_relevancies = retrieveQueryAndGetRelevancies(tf_idf, train_queries, k=cfg.top_k)
            tfidf_val_relevancies = retrieveQueryAndGetRelevancies(tf_idf, val_queries, k=cfg.top_k)
            tfidf_test_relevancies = retrieveQueryAndGetRelevancies(tf_idf, test_queries, k=cfg.top_k)

            ### Evaluate
            train_scores = Evaluate(tfidf_train_relevancies, train_queries)
            val_scores = Evaluate(tfidf_val_relevancies, val_queries)
            test_scores = Evaluate(tfidf_test_relevancies, test_queries)

            print(f'Train results: {train_scores}')
            print(f'Val results: {val_scores}')
            print(f'Test results: {test_scores}')

        case 'bm25':
            ### Initialize BM25 class
            bm25 = BM25(documents=train_rows)
            bm25.EncodeAndAppendUnseenDocumentVectors(corpus.val)
            bm25.EncodeAndAppendUnseenDocumentVectors(test_rows)

            ### Retrieve top-k relevant queries
            bm25_train_relevancies = retrieveQueryAndGetRelevancies(bm25, train_queries, k=cfg.top_k)
            bm25_val_relevancies = retrieveQueryAndGetRelevancies(bm25, val_queries, k=cfg.top_k)
            bm25_test_relevancies = retrieveQueryAndGetRelevancies(bm25, test_queries, k=cfg.top_k)

            ### Evaluate
            train_scores = Evaluate(bm25_train_relevancies, train_queries)
            val_scores = Evaluate(bm25_val_relevancies, val_queries)
            test_scores = Evaluate(bm25_test_relevancies, test_queries)

            print(f'Train results: {train_scores}')
            print(f'Val results: {val_scores}')
            print(f'Test results: {test_scores}')
            
        case 'dpr':
            dpr = DPR(cfg, documents=corpus.all_documents)

            trainer = Trainer()
            t = cfg.training
            
            tokenizer = AutoTokenizer.from_pretrained(cfg.model.tokenizer)
            train_set = QueryDocDataset(train_rows, tokenizer, cfg.model.max_seq_len)
            # We set pick_docs_at_random to False so that the validation queries are measured against the same documents
            # For each batch in the training
            val_set = QueryDocDataset(corpus.val, tokenizer, cfg.model.max_seq_len, pick_docs_at_random=False)

            if (t.run_training):
                last_checkpoint = trainer.train(dpr.query_encoder, dpr.document_encoder, train_set, val_set,
                        epochs=t.epochs, batch_size=t.batch_size, num_workers=t.num_workers,
                        save_path=t.save_dir, version=t.version, device=cfg.device, lr=t.lr,
                        cfg=cfg, dpr=dpr, validation_queries=val_queries, training_queries=train_queries)

                # After training, load weights from last checkpoint into DPR class
                ckpt = torch.load(last_checkpoint, map_location=cfg.device)
                dpr.query_encoder.load_state_dict(ckpt['query_encoder'])
                dpr.document_encoder.load_state_dict(ckpt['document_encoder'])

                encoded_documents_path = save_encoded_documents(dpr, last_checkpoint) # This file simulates a vector db
            else:
                checkpoint_path = cfg.model.get('checkpoint_path')
                encoded_documents_path = cfg.model.get('encoded_documents_path')

                if not checkpoint_path:
                    print("Remember to specify the weights to use in checkpoint, when running without training")
                elif not encoded_documents_path:
                    encoded_documents_path = save_encoded_documents(dpr, checkpoint_path)

            if encoded_documents_path:
                dpr.LoadEncodedDocuments(encoded_documents_path)

            dpr_train_relevancies = retrieveQueryAndGetRelevancies(dpr, train_queries, k=cfg.top_k)
            dpr_val_relevancies  = retrieveQueryAndGetRelevancies(dpr, val_queries,  k=cfg.top_k)
            dpr_test_relevancies = retrieveQueryAndGetRelevancies(dpr, test_queries, k=cfg.top_k)

            train_scores = Evaluate(dpr_train_relevancies,  train_queries)
            val_scores  = Evaluate(dpr_val_relevancies,  val_queries)
            test_scores = Evaluate(dpr_test_relevancies, test_queries)

            print(f'Train results: {train_scores}')
            print(f'Val results: {val_scores}')
            print(f'Test results: {test_scores}')
            print(f'Used dataset: {cfg.dataset.name}')
        case 'dpr-save-encoded-documents':
            if not cfg.model.get('checkpoint_path'):
                raise ValueError("Set model.checkpoint_path to the encoder weights to use")
            # DPR loads checkpoint weights itself
            dpr = DPR(cfg, documents=corpus.all_documents)   
            save_encoded_documents(dpr, cfg.model.checkpoint_path)
        case _:
            print("No method was set!")
    
    
if __name__ == '__main__':
    main()