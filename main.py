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
from omegaconf import OmegaConf

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    ### Prepare queries
    train_queries = [Query(corpus.train['question'][idx], 
                           id=corpus.train['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           ) 
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx],
                    id=corpus.val['query_id'][idx],
                    relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                    )
                    for idx in range(corpus.val.num_rows)
                ]

    if(corpus.test):
        train_queries = [Query(corpus.train['question'][idx],
                           id=corpus.train['query_id'][idx],
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           )
                        for idx in range(corpus.train.num_rows)
                    ]
        test_queries =  [Query(corpus.test['question'][idx],
                            id=corpus.test['query_id'][idx],
                            relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                            )
                        for idx in range(corpus.test.num_rows)
                    ]
        train_split = corpus.train
    else:
        squad_split = 0.8 # 80-20 split on train to get test from it
        train_queries = [Query(corpus.train['question'][idx],
                           id=corpus.train['query_id'][idx],
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           )
                        for idx in range(int(corpus.train.num_rows * squad_split))
                    ]
        test_queries =  [Query(corpus.train['question'][idx],
                            id=corpus.train['query_id'][idx],
                            relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                            )
                        for idx in range(int(corpus.train.num_rows * squad_split), corpus.train.num_rows)
                    ]

        n_train = int(corpus.train.num_rows * 0.8)
        train_split = corpus.train.select(range(n_train))

    match cfg.retriever.method:
        case 'tf_idf':

            ### Initialize TF-IDF class
            tf_idf = TFIDF(documents=corpus.all_documents)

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
            bm25 = BM25(documents=corpus.all_documents)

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
            train_set = QueryDocDataset(train_split, tokenizer, cfg.model.max_seq_len)
            # We set pick_docs_at_random to False so that the validation queries are measured against the same documents
            # For each batch in the training
            val_set = QueryDocDataset(corpus.val, tokenizer, cfg.model.max_seq_len, pick_docs_at_random=False)

            if (t.run_training):
                last_checkpoint = trainer.train(dpr.query_encoder, dpr.document_encoder, train_set, val_set,
                        epochs=t.epochs, batch_size=t.batch_size, num_workers=t.num_workers,
                        save_path=t.save_dir, version=t.version, device=cfg.device, lr=t.lr,
                        cfg=cfg, dpr=dpr, validation_queries=val_queries)

                # After training, load weights from last checkpoint into DPR class
                ckpt = torch.load(last_checkpoint, map_location=cfg.device)
                dpr.query_encoder.load_state_dict(ckpt['query_encoder'])
                dpr.document_encoder.load_state_dict(ckpt['document_encoder'])
            else:
                print("Remember to specify the weigths to use in checkpoint, when running without training")

            # For testing
            # extracted_queries_from_test_queries_objects = [query.text for query in test_queries]
            # print(dpr.CalculateScores(extracted_queries_from_test_queries_objects))

            dpr_train_relevancies = retrieveQueryAndGetRelevancies(dpr, train_queries, k=cfg.top_k)
            dpr_val_relevancies  = retrieveQueryAndGetRelevancies(dpr, val_queries,  k=cfg.top_k)
            dpr_test_relevancies = retrieveQueryAndGetRelevancies(dpr, test_queries, k=cfg.top_k)

            train_scores = Evaluate(dpr_train_relevancies,  train_queries)
            val_scores  = Evaluate(dpr_val_relevancies,  val_queries)
            test_scores = Evaluate(dpr_test_relevancies, test_queries)

            print(f'Train results: {train_scores}')
            print(f'Val results: {val_scores}')
            print(f'Test results: {test_scores}')
        case _:
            print("No method was set!")
    
    
if __name__ == '__main__':
    main()