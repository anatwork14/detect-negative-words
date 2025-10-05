import pandas as pd
import torch

data = pd.read_csv('Reddit_Data.csv')

X = data['clean_comment'].astype(str)

y = data['category'].astype(int)

def tokenize(sentence):
    return sentence.lower().split()

class NegativeWordDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.sentences = [tokenize(s) for s in X]
        self.labels = torch.tensor(y+1, dtype=torch.long)

        # Build vocab if not provided
        
        words = set(w for sent in self.sentences for w in sent)
        self.vocab = {w: i+1 for i, w in enumerate(words)}  # 0 = padding


    def encode_sentence(self, sent, max_len=10):
        ids = [self.vocab.get(w, 0) for w in sent[:max_len]]
        ids += [0] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return self.encode_sentence(self.sentences[idx]), self.labels[idx]
    
dataset = NegativeWordDataset()

print(len(dataset))