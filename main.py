import hydra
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

    match cfg.retriever.method:
        case 'tf_idf':

            ### Initialize TF-IDF class
            tf_idf = TFIDF(documents=corpus.train)
            tf_idf.EncodeAndAppendUnseenDocumentVectors(corpus.val)
            tf_idf.EncodeAndAppendUnseenDocumentVectors(corpus.test)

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
            bm25 = BM25(documents=corpus.train)
            bm25.EncodeAndAppendUnseenDocumentVectors(corpus.val)
            bm25.EncodeAndAppendUnseenDocumentVectors(corpus.test)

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
            
        case _:
            dpr = DPR(cfg)

            trainer = Trainer()
            t = cfg.training
            
            tokenizer = AutoTokenizer.from_pretrained(cfg.model.tokenizer)
            train_set = QueryDocDataset(corpus.train, tokenizer, cfg.model.max_seq_len)
            val_set = QueryDocDataset(corpus.val,   tokenizer, cfg.model.max_seq_len)
            
            trainer.train(dpr.query_encoder, dpr.document_encoder, train_set, val_set,
                        epochs=t.epochs, batch_size=t.batch_size, num_workers=t.num_workers,
                        save_path=t.save_dir, version=t.version, device=cfg.device, lr=t.lr, config=OmegaConf.to_container(cfg, resolve=True))
        
        
            # dpr.GetScore(test_queries, corpus.all_documents)
    
    
if __name__ == '__main__':
    main()