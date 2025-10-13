import os
import random
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def save_checkpoint(path: str, model: nn.Module, optimizer: torch.optim.Optimizer, meta: dict) -> None:
	torch.save({
		"model_state": model.state_dict(),
		"optimizer_state": optimizer.state_dict(),
		**meta,
	}, path)


def build_candidate_mask(vocab_size: int, candidate_indices: List[int], device: torch.device) -> torch.Tensor:
	mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
	if candidate_indices:
		idx = torch.tensor(candidate_indices, dtype=torch.long, device=device)
		mask[idx] = True
	return mask


def apply_candidate_mask(logits: torch.Tensor, candidate_mask: Optional[torch.Tensor]) -> torch.Tensor:
	if candidate_mask is None:
		return logits
	# set non-candidate logits to large negative
	masked = logits.masked_fill(~candidate_mask.unsqueeze(0), -1e9)
	return masked


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, candidate_mask: Optional[torch.Tensor] = None) -> float:
	model.eval()
	correct = 0
	total = 0
	with torch.no_grad():
		for batch in loader:
			stories, story_lens, questions, question_lens, answers = batch
			stories = stories.to(device)
			story_lens = story_lens.to(device)
			questions = questions.to(device)
			question_lens = question_lens.to(device)
			answers = answers.to(device)
			logits, _ = model(stories, story_lens, questions, question_lens)
			logits = apply_candidate_mask(logits, candidate_mask)
			preds = logits.argmax(dim=-1)
			correct += (preds == answers).sum().item()
			total += answers.size(0)
	return correct / max(total, 1)


def select_pe_te_variant(model_name: str, vocab_size: int, emb_dim: int, hops: int, dropout: float, train_loader: DataLoader, val_loader: DataLoader, device: torch.device) -> Tuple[bool, bool]:
	# Try combinations quickly on a small subset of batches and pick best val acc
	variants = [(True, True), (True, False), (False, True), (False, False)]
	results = []
	for pe, te in variants:
		if model_name == "memn2n":
			from src.models.memn2n import MemN2N
			model = MemN2N(vocab_size=vocab_size, embedding_dim=emb_dim, hops=hops, dropout=dropout, use_position_encoding=pe, use_temporal_encoding=te).to(device)
		else:
			from src.models.lstm_memn2n import LSTMMemN2N
			model = LSTMMemN2N(vocab_size=vocab_size, embedding_dim=emb_dim, hops=hops, dropout=dropout, use_position_encoding=pe, use_temporal_encoding=te).to(device)
		optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
		criterion = nn.CrossEntropyLoss()

		# train for 1 epoch on at most 2 batches
		model.train()
		num_batches = 0
		for batch in train_loader:
			stories, story_lens, questions, question_lens, answers = batch
			stories = stories.to(device)
			story_lens = story_lens.to(device)
			questions = questions.to(device)
			question_lens = question_lens.to(device)
			answers = answers.to(device)

			optimizer.zero_grad(set_to_none=True)
			logits, _ = model(stories, story_lens, questions, question_lens)
			loss = criterion(logits, answers)
			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), 40.0)
			optimizer.step()
			num_batches += 1
			if num_batches >= 2:
				break
		val_acc = evaluate_model(model, val_loader, device)
		results.append((val_acc, pe, te))
	results.sort(reverse=True)
	_, best_pe, best_te = results[0]
	return best_pe, best_te


def plot_attention_examples(model: nn.Module, loader: DataLoader, idx2word: List[str], device: torch.device, num_examples: int = 2) -> None:
	model.eval()
	shown = 0
	with torch.no_grad():
		for batch in loader:
			stories, story_lens, questions, question_lens, answers = batch
			stories = stories.to(device)
			story_lens = story_lens.to(device)
			questions = questions.to(device)
			question_lens = question_lens.to(device)
			answers = answers.to(device)
			logits, attns = model(stories, story_lens, questions, question_lens)
			# attns: List[hops] of (batch, num_sentences)
			batch_size = stories.size(0)
			for i in range(min(batch_size, num_examples - shown)):
				if not attns:
					continue
				heat = torch.stack([a[i] for a in attns]).cpu().numpy()  # (hops, sentences)
				plt.figure(figsize=(4, 2.5))
				plt.imshow(heat, aspect='auto', cmap='viridis')
				plt.colorbar()
				plt.title("Attention heatmap (hops x sentences)")
				plt.xlabel("Sentence idx")
				plt.ylabel("Hop")
				plt.tight_layout()
				plt.show()
				shown += 1
				if shown >= num_examples:
					return
