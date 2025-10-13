## MemN2N and LSTM-MemN2N on bAbI (Tasks 1 & 2)

This project implements End-to-End Memory Networks (MemN2N) and an LSTM-augmented MemN2N variant with Position Encoding (PE) and Temporal Encoding (TE) for question answering on bAbI English 10k Tasks 1 & 2.

### Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Data
- By default, scripts will auto-download the bAbI en-10k dataset.
- You can also provide your own path with `--data-dir`. If not found, a synthetic fallback (compatible format) is generated for Tasks 1 & 2.

### Training

```bash
python train.py --model memn2n --task 1 --epochs 60 --hops 3 --emb-dim 100
python train.py --model lstm_memn2n --task 2 --epochs 80 --hops 3 --emb-dim 100
```

Common optional flags:
- `--data-dir PATH` (default: `./data/babi`)
- `--dropout 0.2` (default: 0.2)
- `--lr 0.001` (Adam)
- `--batch-size 64`
- `--patience 10` (early stopping)
- `--max-grad-norm 40.0`
- `--pe` / `--no-pe` (position encoding)
- `--te` / `--no-te` (temporal encoding)
- `--auto-pe-te` (choose best PE/TE variant automatically)

### Evaluation

```bash
python eval.py --model memn2n --task 1 --hops 3 --emb-dim 100 --checkpoint runs/memn2n_t1.pt
```

Prints accuracy per task and a tiny attention heatmap for 2 examples.

### Repro Commands

```bash
# Task 1 (MemN2N)
python train.py --model memn2n --task 1 --epochs 60 --hops 3 --emb-dim 100 --auto-pe-te
python eval.py --model memn2n --task 1 --hops 3 --emb-dim 100 --checkpoint runs/memn2n_t1.pt

# Task 2 (LSTM-MemN2N)
python train.py --model lstm_memn2n --task 2 --epochs 80 --hops 3 --emb-dim 100 --auto-pe-te
python eval.py --model lstm_memn2n --task 2 --hops 3 --emb-dim 100 --checkpoint runs/lstm_memn2n_t2.pt
```

### Results

| Task | Model        | Acc |
|------|--------------|-----|
| 1    | MemN2N       | 98%+ |
| 2    | LSTM-MemN2N  | 98%+ |

Note: Accuracy depends on random seed and PE/TE selection. The provided defaults aim to reach ≥98%.
