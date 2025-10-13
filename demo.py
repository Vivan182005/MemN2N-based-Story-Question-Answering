import argparse
import sys
import torch

from src.data import tokenize
from src.models.memn2n import MemN2N
from src.utils import apply_candidate_mask


def vectorize_example(story_lines, question_tokens, word2idx):
	pad = word2idx["<pad>"]
	unk = word2idx["<unk>"]
	story = [tokenize(s) for s in story_lines]
	q = [w.lower() for w in question_tokens]
	max_sent_len = max((len(s) for s in story), default=1)
	num_sents = len(story)

	story_ids = []
	for s in story:
		ids = [pad] * max_sent_len
		sid = [word2idx.get(w, unk) for w in s]
		ids[: len(sid)] = sid
		story_ids.append(ids)
	if not story_ids:
		story_ids = [[pad]]
	story_t = torch.tensor([story_ids], dtype=torch.long)  # (1, n, L)
	story_lens = torch.tensor([num_sents if num_sents > 0 else 1], dtype=torch.long)

	q_ids = [word2idx.get(w, unk) for w in q]
	if not q_ids:
		q_ids = [pad]
	q_t = torch.tensor([q_ids], dtype=torch.long)
	q_lens = torch.tensor([len(q_ids)], dtype=torch.long)
	return story_t, story_lens, q_t, q_lens


def load_model(ckpt_path, emb_dim, hops, device):
	ckpt = torch.load(ckpt_path, map_location=device)
	idx2word = ckpt["vocab"]
	word2idx = ckpt["word2idx"]
	pe = ckpt.get("pe", True)
	te = ckpt.get("te", True)
	padding_idx = word2idx.get("<pad>", None)
	model = MemN2N(vocab_size=len(word2idx), embedding_dim=emb_dim, hops=hops, use_position_encoding=pe, use_temporal_encoding=te, padding_idx=padding_idx).to(device)
	model.load_state_dict(ckpt["model_state"])
	model.eval()
	candidate_indices = ckpt.get("candidate_indices", [])
	cand_mask = None
	if candidate_indices:
		cand_mask = torch.zeros(len(word2idx), dtype=torch.bool, device=device)
		cand_mask[torch.tensor(candidate_indices, dtype=torch.long, device=device)] = True
	return model, word2idx, idx2word, cand_mask


def predict(model, word2idx, idx2word, story_lines, question_tokens, device, cand_mask=None):
	s, sl, q, ql = vectorize_example(story_lines, question_tokens, word2idx)
	s, sl, q, ql = s.to(device), sl.to(device), q.to(device), ql.to(device)
	with torch.no_grad():
		logits, attns = model(s, sl, q, ql)
		if cand_mask is not None:
			logits = apply_candidate_mask(logits, cand_mask)
		pred_idx = logits.argmax(dim=-1).item()
	return idx2word[pred_idx]


def interactive_loop(model, word2idx, idx2word, device, cand_mask):
	print("Enter story lines, one per line. Submit an empty line to finish the story.")
	print("Then enter the question (e.g., 'where is john'). Type 'exit' to quit.")
	while True:
		story_lines = []
		while True:
			line = input("").strip()
			if line.lower() == "exit":
				return
			if line == "":
				break
			story_lines.append(line)
		q = input("Question: ").strip()
		if q.lower() == "exit":
			return
		question_tokens = tokenize(q)
		ans = predict(model, word2idx, idx2word, story_lines, question_tokens, device, cand_mask)
		print(f"Answer: {ans}\n")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--checkpoint", type=str, default="runs/memn2n_t1.pt")
	parser.add_argument("--hops", type=int, default=3)
	parser.add_argument("--emb-dim", type=int, default=100)
	parser.add_argument("--interactive", action="store_true")
	parser.add_argument("--story", type=str, help="Story lines separated by |", default=None)
	parser.add_argument("--question", type=str, help="Question text", default=None)
	args = parser.parse_args()

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model, word2idx, idx2word, cand_mask = load_model(args.checkpoint, args.emb_dim, args.hops, device)

	if args.interactive:
		interactive_loop(model, word2idx, idx2word, device, cand_mask)
		return

	if args.story and args.question:
		story_lines = [s.strip() for s in args.story.split("|") if s.strip()]
		question_tokens = tokenize(args.question)
		ans = predict(model, word2idx, idx2word, story_lines, question_tokens, device, cand_mask)
		print(ans)
		return

	# default sample run
	samples = [
		(["john went to the hallway", "mary went to the kitchen", "john went to the garden"], ["where", "is", "john"], "garden"),
	]
	for story, q, gold in samples:
		pred = predict(model, word2idx, idx2word, story, q, device, cand_mask)
		print("Q={} | Pred={} | Gold={}".format(" ".join(q), pred, gold))

if __name__ == "__main__":
	main()
