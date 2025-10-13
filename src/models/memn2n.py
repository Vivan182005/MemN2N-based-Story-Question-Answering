from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_position_encoding(sentence_len: int, embedding_dim: int, device: torch.device) -> torch.Tensor:
    # From Sukhbaatar et al. MemN2N: l,j index starting at 1
    pe = torch.zeros(sentence_len, embedding_dim, device=device)
    for j in range(1, sentence_len + 1):
        for d in range(1, embedding_dim + 1):
            pe[j - 1, d - 1] = (1 - j / sentence_len) - (d / embedding_dim) * (1 - 2 * j / sentence_len)
    return pe  # (L, D)


class MemN2N(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 100, hops: int = 3, dropout: float = 0.2, use_position_encoding: bool = True, use_temporal_encoding: bool = True, padding_idx: int | None = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hops = hops
        self.use_position_encoding = use_position_encoding
        self.use_temporal_encoding = use_temporal_encoding

        self.A = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx if padding_idx is not None else -1)
        self.C = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx if padding_idx is not None else -1)
        self.B = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx if padding_idx is not None else -1)  # for questions

        if use_temporal_encoding:
            # temporal encoding vectors per hop are typically per sentence idx; set a max of 200 sentences
            self.max_sentences = 200
            self.TA = nn.Parameter(torch.randn(self.max_sentences, embedding_dim) * 0.1)
            self.TC = nn.Parameter(torch.randn(self.max_sentences, embedding_dim) * 0.1)
        else:
            self.register_parameter("TA", None)
            self.register_parameter("TC", None)
        self.dropout = nn.Dropout(dropout)
        self.W = nn.Linear(embedding_dim, vocab_size)

    def sentence_embedding(self, sentences: torch.Tensor, emb: nn.Embedding, pe: torch.Tensor | None, T: torch.Tensor | None) -> torch.Tensor:
        # sentences: (batch, num_sents, sent_len)
        bsz, ns, sl = sentences.size()
        x = emb(sentences)  # (b, n, L, D)
        if pe is not None:
            x = x * pe  # broadcast (L,D)
        m = x.sum(dim=2)  # (b, n, D)
        if T is not None:
            idx = torch.arange(ns, device=sentences.device)
            Tns = T[idx]  # (n,D)
            m = m + Tns.unsqueeze(0)  # (b,n,D)
        return m

    def forward(self, stories: torch.Tensor, story_lens: torch.Tensor, questions: torch.Tensor, question_lens: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # stories: (b, n, L)  questions: (b, Lq)
        device = stories.device
        bsz, ns, sl = stories.size()
        _, lq = questions.size()
        pe_sent = build_position_encoding(sl, self.embedding_dim, device) if self.use_position_encoding else None
        pe_q = build_position_encoding(lq, self.embedding_dim, device) if self.use_position_encoding else None

        # initial question embedding u
        q_emb = self.B(questions)  # (b, Lq, D)
        if pe_q is not None:
            q_emb = q_emb * pe_q
        u = q_emb.sum(dim=1)  # (b, D)

        attns: List[torch.Tensor] = []
        m = self.sentence_embedding(stories, self.A, pe_sent, self.TA if self.use_temporal_encoding else None)
        c = self.sentence_embedding(stories, self.C, pe_sent, self.TC if self.use_temporal_encoding else None)

        for _ in range(self.hops):
            # attention over sentences with mask for padded sentences
            scores = (m * u.unsqueeze(1)).sum(dim=2)  # (b, n)
            if story_lens is not None:
                mask = torch.arange(ns, device=device).unsqueeze(0) < story_lens.unsqueeze(1)  # (b,n)
                scores = scores.masked_fill(~mask, float('-inf'))
            p = F.softmax(scores, dim=1)  # (b, n)
            attns.append(p.detach())
            o = (p.unsqueeze(2) * c).sum(dim=1)  # (b, D)
            u = u + self.dropout(o)
        logits = self.W(self.dropout(u))  # (b, vocab)
        return logits, attns
