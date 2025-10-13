import argparse
import torch
from torch.utils.data import DataLoader

from src.data import load_babi_task, BabiDataset, build_vocab, Collator
from src.models.memn2n import MemN2N
from src.models.lstm_memn2n import LSTMMemN2N
from src.utils import evaluate_model, plot_attention_examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MemN2N / LSTM-MemN2N on bAbI Tasks 1 & 2")
    parser.add_argument("--model", choices=["memn2n", "lstm_memn2n"], default="memn2n")
    parser.add_argument("--task", type=int, choices=[1, 2], default=1)
    parser.add_argument("--data-dir", type=str, default="./data/babi")
    parser.add_argument("--hops", type=int, default=3)
    parser.add_argument("--emb-dim", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoint", type=str, required=True)
    return parser.parse_args()


def build_model(model_name: str, vocab_size: int, emb_dim: int, hops: int, pe: bool, te: bool, device: torch.device):
    if model_name == "memn2n":
        model = MemN2N(vocab_size=vocab_size, embedding_dim=emb_dim, hops=hops, use_position_encoding=pe, use_temporal_encoding=te)
    else:
        model = LSTMMemN2N(vocab_size=vocab_size, embedding_dim=emb_dim, hops=hops, use_position_encoding=pe, use_temporal_encoding=te)
    return model.to(device)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    idx2word = ckpt["vocab"]
    word2idx = ckpt["word2idx"]
    pe = ckpt.get("pe", True)
    te = ckpt.get("te", True)

    train_data, val_data, test_data = load_babi_task(args.data_dir, args.task)

    test_ds = BabiDataset(test_data, word2idx)
    collate = Collator(word2idx)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = build_model(args.model, vocab_size=len(word2idx), emb_dim=args.emb_dim, hops=args.hops, pe=pe, te=te, device=device)
    model.load_state_dict(ckpt["model_state"])

    acc = evaluate_model(model, test_loader, device)
    print(f"Test accuracy: {acc:.2%}")

    plot_attention_examples(model, test_loader, idx2word, device, num_examples=2)


if __name__ == "__main__":
    main()
