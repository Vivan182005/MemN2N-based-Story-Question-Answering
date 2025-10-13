from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memn2n import build_position_encoding


class LSTMMemN2N(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 100, hops: int = 3, dropout: float = 0.2, use_position_encoding: bool = True, use_temporal_encoding: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hops = hops
        self.use_position_encoding = use_position_encoding
        self.use_temporal_encoding = use_temporal_encoding

        self.A = nn.Embedding(vocab_size, embedding_dim)
        self.C = nn.Embedding(vocab_size, embedding_dim)
        self.B = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(input_size=embedding_dim, hidden_size=embedding_dim, num_layers=1, batch_first=True)

        if use_temporal_encoding:
            self.max_sentences = 200
            self.TA = nn.Parameter(torch.randn(self.max_sentences, embedding_dim) * 0.1)
            self.TC = nn.Parameter(torch.randn(self.max_sentences, embedding_dim) * 0.1)
        else:
            self.register_parameter("TA", None)
            self.register_parameter("TC", None)
        self.dropout = nn.Dropout(dropout)
        self.W = nn.Linear(embedding_dim, vocab_size)

    def sentence_embedding(self, sentences: torch.Tensor, emb: nn.Embedding, pe: torch.Tensor | None, T: torch.Tensor | None) -> torch.Tensor:
        bsz, ns, sl = sentences.size()
        x = emb(sentences)  # (b, n, L, D)
        if pe is not None:
            x = x * pe
        x = x.view(bsz * ns, sl, -1)
        out, (h, _) = self.lstm(x)
        m = h.squeeze(0).view(bsz, ns, -1)
        if T is not None:
            idx = torch.arange(ns, device=sentences.device)
            Tns = T[idx]
            m = m + Tns.unsqueeze(0)
        return m

    def forward(self, stories: torch.Tensor, story_lens: torch.Tensor, questions: torch.Tensor, question_lens: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        device = stories.device
        bsz, ns, sl = stories.size()
        _, lq = questions.size()
        pe_sent = build_position_encoding(sl, self.embedding_dim, device) if self.use_position_encoding else None
        pe_q = build_position_encoding(lq, self.embedding_dim, device) if self.use_position_encoding else None

        q_emb = self.B(questions)
        if pe_q is not None:
            q_emb = q_emb * pe_q
        out, (h, _) = self.lstm(q_emb)
        u = h.squeeze(0)

        attns: list[torch.Tensor] = []
        m = self.sentence_embedding(stories, self.A, pe_sent, self.TA if self.use_temporal_encoding else None)
        c = self.sentence_embedding(stories, self.C, pe_sent, self.TC if self.use_temporal_encoding else None)

        for _ in range(self.hops):
            p = torch.softmax((m * u.unsqueeze(1)).sum(dim=2), dim=1)
            attns.append(p.detach())
            o = (p.unsqueeze(2) * c).sum(dim=1)
            u = u + self.dropout(o)
        logits = self.W(self.dropout(u))
        return logits, attns
