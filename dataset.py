import torch as t
import torch.utils.data as data
import numpy as np
import random
from collections import Counter
import os
def build_vocab(txt_file, min_freq=1, max_size=None, special_tokens=['<PAD>', '<UNK>'], save=False):
    """
    Build vocab from txt file: <text>\t<label>
    - min_freq: min freq a word can put into vocab
    - max_size: max words in vocab (None nếu không giới hạn)
    - special_tokens: 
    """
    counter = Counter()
    total_lines = 0
    skipped_lines = 0
    skipped = []
    
    with open(txt_file, encoding="utf8") as f:
        for line_num, line in enumerate(f, 1):
            total_lines += 1
            line = line.strip()
            if not line:
                skipped_lines += 1
                skipped.append(line_num)
                continue
                
            if '\t' not in line:
                text = line
                skipped_lines += 1
                skipped.append(line_num)
            else:
                try:
                    text, _ = line.split('\t', 1)  
                except ValueError:
                    print(f"Warning: Line {line_num} has unexpected format: '{line}'")
                    skipped_lines += 1
                    skipped.append(line_num)
                    continue
            
            words = text.strip().split()
            counter.update(words)

    vocab = {tok: idx for idx, tok in enumerate(special_tokens)}

    for word, freq in counter.most_common():
        if freq < min_freq:
            continue
        if max_size and len(vocab) >= max_size:
            break
        if word not in vocab:
            vocab[word] = len(vocab)
            
    print(f"Processed {total_lines} lines, skipped {skipped_lines} lines at {skipped}")
    print(f"Vocabulary size: {len(vocab)} words")
            
    def save_vocab(vocab, path):
        with open(path, 'w', encoding='utf-8') as f:
            for word, idx in vocab.items():
                f.write(f'{word}\t{idx}\n')

    if save:
        os.makedirs('vocab', exist_ok=True)
        path = os.path.join('vocab', 'vocab.txt')
        save_vocab(vocab, path)

    return vocab

def load_vocab(path):
    vocab = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            word, idx = line.strip().split('\t')
            vocab[word] = int(idx)
    return vocab

class SemDataset(data.Dataset):
    def __init__(self, 
                txt_file, 
                vocab,
                mapping=False,
                label_map=None, 
                max_len=256, 
                augment=True, 
                train_mode=True):
        """
        txt_file: path to .txt file, each line: <text>\t<label>
        vocab: dict word -> id
        label_map: label string -> id (default: {'positive': 2, 'negative': 0, 'neutral': 1})
        """
        self.vocab = vocab
        self.max_len = max_len
        self.augment = augment
        self.train_mode = train_mode
        self.mapping = mapping
        self.label_map = label_map or {'positive': 2, 'negative': 0, 'neutral': 1}
        self.data = []

        with open(txt_file, encoding="utf8") as f:
            for line in f:
                if '\t' not in line:
                    continue
                text, label = line.strip().split('\t')
                token_ids = self.text_to_ids(text)

                if self.mapping:
                    label_id = self.label_map.get(label.strip().lower())
                    if label_id is not None:
                        self.data.append((token_ids, label_id))
                else:
                    try:
                        label_id = int(label.strip())
                        self.data.append((token_ids, label_id))
                    except ValueError:
                        continue  # Bỏ qua label không hợp lệ

        self.len_ = len(self.data)
            

    def text_to_ids(self, text):
        tokens = text.strip().split()
        ids = [self.vocab.get(w, self.vocab.get('<UNK>', 0)) for w in tokens]
        return np.array(ids[:self.max_len] + [0] * max(0, self.max_len - len(ids)))

    def dropout(self, arr, p=0.3):
        arr = arr.copy()
        num_drop = int(len(arr) * p)
        drop_idx = np.random.choice(len(arr), num_drop, replace=False)
        arr[drop_idx] = 0
        return arr

    def shuffle(self, arr):
        arr = arr.copy()
        np.random.shuffle(arr)
        return arr

    def __getitem__(self, index):
        token_ids, label = self.data[index]

        if self.train_mode and self.augment:
            if random.random() > 0.5:
                token_ids = self.dropout(token_ids, p=0.3)
            else:
                token_ids = self.shuffle(token_ids)

        token_tensor = t.from_numpy(token_ids).long()
        label_tensor = t.tensor(label).long()
        return token_tensor, label_tensor

    def __len__(self):
        return self.len_
