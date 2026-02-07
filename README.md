## MemN2N and LSTM-MemN2N on bAbI (Tasks 1 & 2)

This project implements End-to-End Memory Networks (MemN2N) and an LSTM-augmented MemN2N variant with Position Encoding (PE) and Temporal Encoding (TE) for question answering on bAbI English 10k Tasks 1 & 2.

### Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip3 install --upgrade pip
pip3 install -r requirements.txt
```

Data path used by default examples:
- /Users/vivannaik/Desktop/ML_MINIPROJECT/data/tasks_1-20_v1-2/en-10k

### Training

```bash
python3 train.py \
  --model memn2n \
  --task 1 \
  --data-dir /Users/vivannaik/Desktop/ML_MINIPROJECT/data \
  --epochs 80 \
  --hops 3 \
  --emb-dim 100 \
  --dropout 0.1 \
  --lr 5e-4 \
  --auto-pe-te
```

- Features: PE/TE toggles with auto-selection, Adam, early stopping, gradient clip, dropout.
- Best checkpoint: `runs/memn2n_t1.pt`

### Evaluation (accuracy + attention heatmaps)

```bash
python3 eval.py \
  --model memn2n \
  --task 1 \
  --data-dir /Users/vivannaik/Desktop/ML_MINIPROJECT/data \
  --hops 3 \
  --emb-dim 100 \
  --checkpoint runs/memn2n_t1.pt
```

### Ask Questions (CLI)

- One-shot format (story inline):
```bash
python3 demo.py \
  --checkpoint runs/memn2n_t1.pt \
  --hops 3 \
  --emb-dim 100 \
  --story "john went to the hallway|mary went to the kitchen|john went to the garden" \
  --question "where is john"
```
- Interactive session (multiple QAs):
```bash
python3 demo.py --checkpoint runs/memn2n_t1.pt --hops 3 --emb-dim 100 --interactive
```


### Results

| Task | Model   | Hops | Dim | Acc (test) |
|------|---------|------|-----|------------|
| 1    | MemN2N  | 3    | 100 | 99.40%     |

Note: Accuracy depends on seed and PE/TE selection. Defaults aim for ≥98%.

### Tips
- If you see Matplotlib cache warnings:
```bash
export MPLCONFIGDIR=$(pwd)/.mpl && mkdir -p .mpl
```
- Data fallback: if bAbI isn’t found, scripts can auto-download or generate synthetic Task 1/2 data.

### Troubleshooting

- Missing dataset (en-10k):
  - Ensure it exists at `data/tasks_1-20_v1-2/en-10k`. Otherwise, set `--data-dir` to the parent `data` folder and the code will try to auto-download; if that fails, it will use synthetic data.
- Checkpoint not found:
  - Train first so `runs/memn2n_t1.pt` is created, or pass `--checkpoint` to an existing file.
- Matplotlib permission/cache issues:
  - Set `MPLCONFIGDIR` as above before running `eval.py` to plot attention.
- CUDA out of memory / no GPU:
  - It automatically falls back to CPU. You can reduce `--batch-size` if you hit OOM.
- Reproducibility:
  - Use `--seed` in `train.py` to fix randomness.

### .gitignore (recommended)

Add a `.gitignore` with:

```gitignore
.venv/
__pycache__/
*.pyc
.mpl/

# Training artifacts
runs/*.pt
runs/*.log
runs/*.pid

# Large archives/datasets (optional)
data/tasks_1-20_v1-2.tar.gz
data/babi_tasks.tar.gz
data/tasks_1-20_v1-2/hn/
data/tasks_1-20_v1-2/hn-10k/
data/tasks_1-20_v1-2/shuffled/
data/tasks_1-20_v1-2/shuffled-10k/
```
# MemN2N-based-Story-Question-Answering
