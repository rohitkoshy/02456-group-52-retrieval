import random, torch
from torch.utils.data import Dataset

class QueryDocDataset(Dataset):
    def __init__(self, split, tokenizer, max_len):
        self.questions = list(split['question'])
        self.docs = list(split['text'])
        self.tok, self.max_len = tokenizer, max_len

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
        if isinstance(docs, str):   # SQuAD: If there is a single document per query, leave it
            doc = docs
        else:                       # FiQA: pick a random document per query
            doc = random.choice(docs)
        return self._enc(self.questions[i]), self._enc(doc)
