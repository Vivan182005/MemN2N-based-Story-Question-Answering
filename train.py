import argparse
import os
from typing import Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import load_babi_task, BabiDataset, build_vocab, Collator
from src.models.memn2n import MemN2N
from src.models.lstm_memn2n import LSTMMemN2N
from src.utils import set_seed, save_checkpoint, evaluate_model, select_pe_te_variant, build_candidate_mask, apply_candidate_mask


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train MemN2N / LSTM-MemN2N on bAbI Tasks 1 & 2")
	parser.add_argument("--model", choices=["memn2n", "lstm_memn2n"], default="memn2n")
	parser.add_argument("--task", type=int, choices=[1, 2], default=1)
	parser.add_argument("--data-dir", type=str, default="./data/babi")
	parser.add_argument("--epochs", type=int, default=60)
	parser.add_argument("--hops", type=int, default=3)
	parser.add_argument("--emb-dim", type=int, default=100)
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--dropout", type=float, default=0.2)
	parser.add_argument("--patience", type=int, default=10)
	parser.add_argument("--max-grad-norm", type=float, default=40.0)
	parser.add_argument("--pe", dest="pe", action="store_true")
	parser.add_argument("--no-pe", dest="pe", action="store_false")
	parser.set_defaults(pe=True)
	parser.add_argument("--te", dest="te", action="store_true")
	parser.add_argument("--no-te", dest="te", action="store_false")
	parser.set_defaults(te=True)
	parser.add_argument("--auto-pe-te", action="store_true")
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--runs-dir", type=str, default="runs")
	return parser.parse_args()


def build_model(model_name: str, vocab_size: int, emb_dim: int, hops: int, dropout: float, pe: bool, te: bool, padding_idx: int, device: torch.device):
	if model_name == "memn2n":
		model = MemN2N(vocab_size=vocab_size, embedding_dim=emb_dim, hops=hops, dropout=dropout, use_position_encoding=pe, use_temporal_encoding=te, padding_idx=padding_idx)
	else:
		model = LSTMMemN2N(vocab_size=vocab_size, embedding_dim=emb_dim, hops=hops, dropout=dropout, use_position_encoding=pe, use_temporal_encoding=te)
	return model.to(device)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module, max_grad_norm: float, device: torch.device, candidate_mask: torch.Tensor | None) -> float:
	model.train()
	total_loss = 0.0
	for batch in tqdm(loader, desc="train", leave=False):
		stories, story_lens, questions, question_lens, answers = batch
		stories = stories.to(device)
		story_lens = story_lens.to(device)
		questions = questions.to(device)
		question_lens = question_lens.to(device)
		answers = answers.to(device)

		optimizer.zero_grad(set_to_none=True)
		logits, _ = model(stories, story_lens, questions, question_lens)
		logits = apply_candidate_mask(logits, candidate_mask)
		loss = criterion(logits, answers)
		loss.backward()
		torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
		optimizer.step()
		total_loss += loss.item() * stories.size(0)
	return total_loss / len(loader.dataset)


def extract_answer_candidates(train_data: List[tuple], word2idx: dict) -> List[int]:
	cands = set()
	for story, q, a in train_data:
		idx = word2idx.get(a)
		if idx is not None:
			cands.add(idx)
	return sorted(cands)


def main():
	args = parse_args()
	set_seed(args.seed)
	os.makedirs(args.runs_dir, exist_ok=True)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	train_data, val_data, test_data = load_babi_task(args.data_dir, args.task)

	word2idx, idx2word = build_vocab([train_data, val_data, test_data])
	vocab_size = len(word2idx)
	pad_idx = word2idx["<pad>"]

	train_ds = BabiDataset(train_data, word2idx)
	val_ds = BabiDataset(val_data, word2idx)
	test_ds = BabiDataset(test_data, word2idx)

	collate = Collator(word2idx)
	train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
	val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
	test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

	# restrict predictions to answer candidates from training answers
	candidate_indices = extract_answer_candidates(train_data, word2idx)
	candidate_mask = build_candidate_mask(vocab_size, candidate_indices, device)

	if args.auto_pe_te:
		pe, te = select_pe_te_variant(args.model, vocab_size, args.emb_dim, args.hops, args.dropout, train_loader, val_loader, device)
	else:
		pe, te = args.pe, args.te

	model = build_model(args.model, vocab_size, args.emb_dim, args.hops, args.dropout, pe, te, pad_idx, device)

	criterion = nn.CrossEntropyLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

	best_val_acc = 0.0
	patience_left = args.patience
	best_path = os.path.join(args.runs_dir, f"{args.model}_t{args.task}.pt")

	for epoch in range(1, args.epochs + 1):
		train_loss = train_one_epoch(model, train_loader, optimizer, criterion, args.max_grad_norm, device, candidate_mask)
		val_acc = evaluate_model(model, val_loader, device, candidate_mask)
		print(f"Epoch {epoch}: loss={train_loss:.4f} val_acc={val_acc:.2%}")

		if val_acc > best_val_acc:
			best_val_acc = val_acc
			patience_left = args.patience
			save_checkpoint(best_path, model, optimizer, {
				"epoch": epoch,
				"val_acc": val_acc,
				"pe": pe,
				"te": te,
				"vocab": idx2word,
				"word2idx": word2idx,
				"config": vars(args),
				"candidate_indices": candidate_indices,
			})
			print(f"Saved best checkpoint to {best_path}")
		else:
			patience_left -= 1
			if patience_left == 0:
				print("Early stopping.")
				break

	# final eval on test
	print("Loading best checkpoint for test eval...")
	ckpt = torch.load(best_path, map_location=device)
	model.load_state_dict(ckpt["model_state"])
	test_acc = evaluate_model(model, test_loader, device, candidate_mask)
	print(f"Test accuracy: {test_acc:.2%}")


if __name__ == "__main__":
	main()
