import torch
import torch.nn as nn
import numpy as np
import os
import time
import math

def kmax_pooling(x, dim, k):
    index = x.topk(k, dim=dim)[1].sort(dim=dim)[0]
    return x.gather(dim, index)
    
def attention(q, k, v, dropout=None):
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    attn_weights = torch.nn.functional.softmax(scores, dim=-1)
    if dropout is not None:
        attn_weights = dropout(attn_weights)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights

class MultiheadAttentionLayer(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super(MultiheadAttentionLayer, self).__init__()
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(dropout)
        self.final_dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        context, attn_weights = attention(q, k, v, dropout=self.attn_dropout)

        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)

        output = self.out_proj(context)
        output = self.final_dropout(output)

        return output, attn_weights

class AttLSTM(nn.Module): 
    def __init__(self,
                kmax_pooling,
                hidden_size,
                num_layers,
                num_classes,
                linear_hidden_size,
                embedding_path,
                embedding_dim,
                vocab,
                use_attention=False,
                pooling=None,
                type_='default',
                static=False,
                bidirection = True,
                dropout = 0.5,
                num_heads = 8
                ):
        super(AttLSTM, self).__init__()

        self.model_name = 'LSTM'
        self.type_ = type_
        self.kmax_pooling = kmax_pooling
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.linear_hidden_size = linear_hidden_size
        self.embedding_path = embedding_path
        self.embedding_dim = embedding_dim
        self.vocab = vocab
        self.vocab_size = len(self.vocab)
        self.static = static
        self.use_attention = use_attention
        self.pooling = pooling
        self.bidirection = bidirection
        self.dropout = dropout
        self.num_heads = num_heads
        
        self.encoder = nn.Embedding(self.vocab_size, self.embedding_dim)

        self.lstm = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            bias=True,
            batch_first=False,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
            bidirectional=self.bidirection
        )
        if self.use_attention:
            self.attention = MultiheadAttentionLayer(self.hidden_size * 2, self.num_heads, self.dropout) 
            fc_input_size = self.hidden_size * 2  # Context vector size
        elif self.pooling == 'kmax':
            fc_input_size = self.kmax_pooling * self.hidden_size * 2
        else:
            fc_input_size = self.hidden_size * 2

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(fc_input_size, self.linear_hidden_size),
            nn.BatchNorm1d(self.linear_hidden_size),
            # nn.LeakyReLU(negative_slope=0.02, inplace=True),
            # nn.Tanh(),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.linear_hidden_size, self.num_classes)
        )
        if self.embedding_path:
            embedding_weights = self.load_pretrained_embedding(self.vocab, self.embedding_path, self.embedding_dim)
            self.encoder.weight.data.copy_(embedding_weights)

    def forward(self, x):
        x = self.encoder(x)
        if self.static:
            x = x.detach()
        x = x.permute(1, 0, 2)
        lstm_out, (final_hidden, _) = self.lstm(x)
        lstm_out = lstm_out.permute(1, 0, 2)
        
        if self.use_attention:
            context, attention_weights = self.attention(lstm_out)
            context = context.mean(dim=1)
            residual = lstm_out.mean(dim=1)
            context = context + residual
            logits = self.fc(context)
            self.last_attention_weights = attention_weights
            
        elif self.pooling == 'kmax':
            lstm_out = lstm_out.permute(0, 2, 1)  
            pooled = kmax_pooling(lstm_out, dim=2, k=self.kmax_pooling)
            out = pooled.view(pooled.size(0), -1)
            logits = self.fc(out)
            
        elif self.pooling == 'mean':
            out = lstm_out.mean(dim=1)  
            logits = self.fc(out)
            
        elif self.pooling == 'last':
            if self.bidirection:
                final_hidden = final_hidden.view(self.num_layers, 2, -1, self.hidden_size)
                last_layer_hidden = final_hidden[-1]
                out = torch.cat([last_layer_hidden[0], last_layer_hidden[1]], dim=1)
            else:
                out = final_hidden[-1]
            logits = self.fc(out)
                
        return logits

    def load_pretrained_embedding(self, word2idx, embedding_path, embedding_dim):
        embeddings = torch.randn(len(word2idx), embedding_dim) * 0.01
        found = 0
        with open(embedding_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) <= 2:
                    continue
                word = parts[0]
                vec = list(map(float, parts[1:]))
                if word in word2idx:
                    embeddings[word2idx[word]] = torch.tensor(vec)
                    found += 1
        print(f"Loaded {found} pretrained embeddings from {embedding_path}")
        return embeddings

    def get_optimizer(self, lr1, lr2=0, weight_decay=0):
        ignored_params = list(map(id, self.encoder.parameters()))
        base_params = filter(lambda p: id(p) not in ignored_params, self.parameters())
        if lr2 is None:
            lr2 = lr1 * 0.5
        optimizer = torch.optim.Adam([
            {'params': base_params, 'weight_decay': weight_decay, 'lr': lr1},
            {'params': self.encoder.parameters(), 'lr': lr2}
        ])
        return optimizer

    def save(self, name: str = None) -> str:
        os.makedirs('checkpoints', exist_ok=True)
        prefix = f'checkpoints/{self.model_name}_{self.type_}_'
        if name is None:
            name = time.strftime('%m%d_%H:%M:%S.pth')
        path = prefix + name
        torch.save(self.state_dict(), path)
        return path

    def load(self, path: str) -> nn.Module:
        print(f"Loading model from {path}")
        data = torch.load(path)
        self.load_state_dict(data)
        return self.cuda()
