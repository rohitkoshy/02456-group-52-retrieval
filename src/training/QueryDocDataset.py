import random, torch
from torch.utils.data import Dataset

class QueryDocDataset(Dataset):
    def __init__(self, split, tokenizer, max_len, pick_docs_at_random=True):
        self.questions = list(split['question'])
        self.docs = list(split['text'])
        self.tok, self.max_len = tokenizer, max_len
        self.pick_docs_at_random = pick_docs_at_random

    def __len__(self):
        return len(self.questions)

    def _enc(self, text):
        '''
        Tokenizes the input
        '''
        return self.tok(text, padding='max_length', truncation=True,
                        max_length=self.max_len, return_tensors='pt')['input_ids'].squeeze(0)

    def __getitem__(self, i):
        '''
        Given the data, tokenizer and max length - it extracts text from class, randomise it,
        and tokenise it using a chosen tokeniser

        This function is used specifically by Dataloader, so it returns a tokenised data
        '''
        docs = self.docs[i]
        # For SQuAD, each row holds 1 context (document) and hence it has 1 string per document
        # It simply repeats questions (of contexts) in many rows
        if isinstance(docs, str):
            doc = docs
        else:                       
        # FiQA has different implementation, where each ground_truth column has a LIST of documents
        # Hhnce, one of them is picked at random
            if self.pick_docs_at_random:
                doc = random.choice(docs)
            else:
                doc = docs[0]
        return self._enc(self.questions[i]), self._enc(doc)
