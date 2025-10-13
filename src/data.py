import os
import re
import tarfile
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None  # type: ignore

Example = Tuple[List[List[str]], List[str], str]


def tokenize(s: str) -> List[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return s.split()


def parse_babi_file(path: str) -> List[Example]:
    data: List[Example] = []
    story: List[List[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            nid_str, rest = line.split(" ", 1)
            nid = int(nid_str)
            if nid == 1:
                story = []
            if "\t" in rest:
                question, answer, _ = rest.split("\t")
                q_tokens = tokenize(question)
                data.append((story.copy(), q_tokens, answer.strip().lower()))
            else:
                sent_tokens = tokenize(rest)
                story.append(sent_tokens)
    return data


def maybe_download_babi(data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    archive_path = os.path.join(data_dir, "tasks_1-20_v1-2.tar.gz")
    extracted_dir = os.path.join(data_dir, "tasks_1-20_v1-2")
    if os.path.isdir(extracted_dir):
        return extracted_dir
    urls = [
        "https://s3.amazonaws.com/fair-data/memn2n/babi/tasks_1-20_v1-2.tar.gz",
        "https://github.com/facebookarchive/bAbI-tasks/raw/main/tasks_1-20_v1-2.tar.gz",
    ]
    if requests is None:
        return ""
    for url in urls:
        try:
            resp = requests.get(url, timeout=30)
            if resp.ok:
                with open(archive_path, "wb") as f:
                    f.write(resp.content)
                with tarfile.open(archive_path, "r:gz") as tar:
                    tar.extractall(path=data_dir)
                return extracted_dir
        except Exception:
            continue
    return ""


def generate_synthetic(task: int, num_train: int, num_test: int) -> Tuple[List[Example], List[Example], List[Example]]:
    rng = np.random.RandomState(0 if task == 1 else 1)
    people = ["john", "mary"]
    places = ["kitchen", "bathroom", "hallway", "garden", "office", "bedroom", "sandbox"]

    def make_example(two_support: bool) -> Example:
        story: List[List[str]] = []
        person = rng.choice(people)
        if two_support:
            p1 = rng.choice(places)
            p2 = rng.choice([p for p in places if p != p1])
            story.append([person, "went", "to", p1])
            story.append([person, "went", "to", p2])
            q = ["where", "is", person]
            a = p2
        else:
            p = rng.choice(places)
            story.append([person, "went", "to", p])
            q = ["where", "is", person]
            a = p
        return story, q, a

    def gen(n: int, two: bool) -> List[Example]:
        return [make_example(two) for _ in range(n)]

    if task == 1:
        return gen(num_train, False), gen(max(1000, num_train // 10), False), gen(num_test, False)
    else:
        return gen(num_train, True), gen(max(1000, num_train // 10), True), gen(num_test, True)


def load_babi_task(data_root: str, task: int) -> Tuple[List[Example], List[Example], List[Example]]:
    en10k = os.path.join(data_root, "tasks_1-20_v1-2", "en-10k")
    base_dir = None
    if os.path.isdir(en10k):
        base_dir = en10k
    else:
        extracted = maybe_download_babi(data_root)
        if extracted:
            base_dir = os.path.join(extracted, "en-10k")
    if base_dir and os.path.isdir(base_dir):
        train_file = None
        test_file = None
        for fname in os.listdir(base_dir):
            if fname.startswith(f"qa{task}_") and fname.endswith("_train.txt"):
                train_file = os.path.join(base_dir, fname)
            if fname.startswith(f"qa{task}_") and fname.endswith("_test.txt"):
                test_file = os.path.join(base_dir, fname)
        if train_file and test_file:
            train = parse_babi_file(train_file)
            test = parse_babi_file(test_file)
            valid = train[: max(1, len(train) // 10)]
            return train, valid, test
    print(f"bAbI not found at {data_root}; using synthetic data for task {task}.")
    return generate_synthetic(task, num_train=10000, num_test=1000)


class BabiDataset(Dataset):
    def __init__(self, examples: List[Example], word2idx: Dict[str, int]):
        self.examples = examples
        self.word2idx = word2idx

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        story, question, answer = self.examples[idx]
        return story, question, answer


def build_vocab(splits: List[List[Example]]) -> Tuple[Dict[str, int], List[str]]:
    tokens = {"<pad>", "<unk>"}
    for split in splits:
        for story, question, answer in split:
            for sent in story:
                for w in sent:
                    tokens.add(w)
            for w in question:
                tokens.add(w)
            tokens.add(answer)
    idx2word = sorted(tokens)
    word2idx = {w: i for i, w in enumerate(idx2word)}
    return word2idx, idx2word


class Collator:
    def __init__(self, word2idx: Dict[str, int]):
        self.word2idx = word2idx
        self.pad_idx = word2idx["<pad>"]
        self.unk_idx = word2idx["<unk>"]

    def sent_to_ids(self, sent: List[str], max_len: int) -> List[int]:
        ids = [self.pad_idx] * max_len
        sid = [self.word2idx.get(w, self.unk_idx) for w in sent]
        ids[: len(sid)] = sid[:max_len]
        return ids

    def __call__(self, batch: List[Any]):
        stories, questions, answers = [], [], []
        max_sents = 0
        max_sent_len = 0
        max_q_len = 0
        for story, q, a in batch:
            max_sents = max(max_sents, len(story))
            for s in story:
                max_sent_len = max(max_sent_len, len(s))
            max_q_len = max(max_q_len, len(q))
        story_tensors = []
        story_lens = []
        for story, q, a in batch:
            story_ids = []
            for i in range(max_sents):
                if i < len(story):
                    story_ids.append(self.sent_to_ids(story[i], max_sent_len))
                else:
                    story_ids.append([self.pad_idx] * max_sent_len)
            story_tensors.append(story_ids)
            story_lens.append(len(story))
        q_tensors = []
        q_lens = []
        for story, q, a in batch:
            q_ids = self.sent_to_ids(q, max_q_len)
            q_tensors.append(q_ids)
            q_lens.append(len(q))
            answers.append(self.word2idx.get(a, self.unk_idx))
        stories_t = torch.tensor(story_tensors, dtype=torch.long)
        story_lens_t = torch.tensor(story_lens, dtype=torch.long)
        questions_t = torch.tensor(q_tensors, dtype=torch.long)
        q_lens_t = torch.tensor(q_lens, dtype=torch.long)
        answers_t = torch.tensor(answers, dtype=torch.long)
        return stories_t, story_lens_t, questions_t, q_lens_t, answers_t
