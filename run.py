import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (RobertaTokenizerFast,
                          RobertaForSequenceClassification,
                          get_cosine_schedule_with_warmup)
from torch.cuda.amp import GradScaler, autocast
from datasets import load_dataset
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, f1_score
from collections import defaultdict

SEEDS        = [42, 1337, 2024]
WINDOW_SIZE  = 512
STRIDE       = 256
BATCH_SIZE   = 4
GRAD_ACCUM   = 4
LR           = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
EPOCHS       = 12
DROPOUT      = 0.3
FOCAL_GAMMA  = 1.0
LABEL_SMOOTH = 0.05
MODEL_NAME   = "roberta-base"
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLARITY_LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
EVASION_LABELS = [
    "Explicit", "Implicit", "General", "Partial/half-answer",
    "Dodging", "Deflection", "Declining to answer",
    "Claims ignorance", "Clarification",
]
C2I_1 = {l: i for i, l in enumerate(CLARITY_LABELS)}
C2I_2 = {l: i for i, l in enumerate(EVASION_LABELS)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def norm_clarity(s):
    s = s.strip()
    return "Ambivalent Reply" if s == "Ambivalent" else s


def load_train_data():
    raw = load_dataset("ailsntua/QEvasion", split="train")
    data = []
    for row in raw:
        cl = norm_clarity(row["clarity_label"])
        ev = row["evasion_label"].strip()
        if cl in C2I_1 and ev in C2I_2:
            data.append({
                "question": row["question"],
                "answer":   row["interview_answer"],
                "label1":   C2I_1[cl],
                "label2":   C2I_2[ev],
            })
    return data


def load_test_texts():
    raw = load_dataset("ailsntua/QEvasion", split="test")
    return [
        f"<question> {r['question'].strip()} </question> "
        f"<answer> {r['interview_answer'].strip()} </answer>"
        for r in raw
    ]


def read_task1_labels(path="/content/task1.txt"):
    label_map = {
        "Clear Reply":      "Clear Reply",
        "Clear Non-Reply":  "Clear Non-Reply",
        "Ambivalent":       "Ambivalent Reply",
        "Ambivalent Reply": "Ambivalent Reply",
    }
    labels = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                labels.append(C2I_1[label_map[line]])
    return labels


def read_task2_labels(path="/content/task2.txt"):
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",", 1)]
            g1 = parts[0]
            g2 = parts[1] if len(parts) == 2 else parts[0]
            pairs.append((C2I_2[g1], C2I_2[g2]))
    return pairs


def resolve_gold_labels(y_pred, gold_pairs):
    y_gold = []
    for pred, (g1, g2) in zip(y_pred, gold_pairs):
        if pred == g1:
            y_gold.append(g1)
        elif pred == g2:
            y_gold.append(g2)
        else:
            y_gold.append(g1)
    return y_gold


tokenizer = RobertaTokenizerFast.from_pretrained(MODEL_NAME)
tokenizer.add_special_tokens({"additional_special_tokens":
    ["<question>", "</question>", "<answer>", "</answer>"]})


def tokenise_sliding_window(text):
    enc = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    ids = enc["input_ids"][0]
    L   = len(ids)

    if L <= WINDOW_SIZE - 2:
        return [tokenizer(text, max_length=WINDOW_SIZE, padding="max_length",
                          truncation=True, return_tensors="pt")]
    windows = []
    start = 0
    while True:
        chunk = ids[start: start + WINDOW_SIZE - 2]
        full  = torch.cat([
            torch.tensor([tokenizer.cls_token_id]),
            chunk,
            torch.tensor([tokenizer.sep_token_id]),
        ])
        pad_len = WINDOW_SIZE - len(full)
        input_ids      = torch.cat([full, torch.zeros(pad_len, dtype=torch.long)])
        attention_mask = torch.cat([
            torch.ones(len(full)), torch.zeros(pad_len)
        ]).long()
        windows.append({
            "input_ids":      input_ids.unsqueeze(0),
            "attention_mask": attention_mask.unsqueeze(0),
        })
        if start + WINDOW_SIZE - 2 >= L:
            break
        start += STRIDE
    return windows


class WindowDataset(Dataset):
    def __init__(self, data, subtask):
        self.samples = []
        key = f"label{subtask}"
        for row in data:
            text = (f"<question> {row['question'].strip()} </question> "
                    f"<answer> {row['answer'].strip()} </answer>")
            for w in tokenise_sliding_window(text):
                self.samples.append((
                    w["input_ids"].squeeze(0),
                    w["attention_mask"].squeeze(0),
                    row[key],
                ))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        ids, mask, label = self.samples[idx]
        return ids, mask, torch.tensor(label, dtype=torch.long)


class FocalCWLoss(nn.Module):
    def __init__(self, class_weights):
        super().__init__()
        self.register_buffer("cw", class_weights)
        self.num_cls = len(class_weights)

    def forward(self, logits, targets):
        with torch.no_grad():
            smooth = torch.full_like(logits, LABEL_SMOOTH / max(self.num_cls - 1, 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - LABEL_SMOOTH)
        log_prob = torch.nn.functional.log_softmax(logits, dim=-1)
        ce       = -(smooth * log_prob).sum(dim=-1)
        prob_t   = (torch.softmax(logits, dim=-1)
                    .gather(1, targets.unsqueeze(1)).squeeze(1))
        focal    = (1 - prob_t) ** FOCAL_GAMMA
        return (self.cw[targets] * focal * ce).mean()


def get_class_weights(data, subtask, num_classes):
    labels = [row[f"label{subtask}"] for row in data]
    cw = compute_class_weight("balanced", classes=np.arange(num_classes), y=labels)
    return torch.tensor(cw, dtype=torch.float32).to(DEVICE)


def build_model(num_labels):
    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        hidden_dropout_prob=DROPOUT,
        attention_probs_dropout_prob=DROPOUT,
    )
    model.resize_token_embeddings(len(tokenizer))
    return model.to(DEVICE)


def train_one(seed, subtask, train_data):
    set_seed(seed)
    num_labels = 3 if subtask == 1 else 9
    cw         = get_class_weights(train_data, subtask, num_labels)
    loss_fn    = FocalCWLoss(cw)
    dataset    = WindowDataset(train_data, subtask)
    loader     = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=2, pin_memory=True)
    model      = build_model(num_labels)
    optimizer  = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps  = (len(loader) // GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler  = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler     = GradScaler()

    model.train()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        total_loss = 0.0
        for step, (ids, mask, labels) in enumerate(loader):
            ids, mask, labels = ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
            with autocast():
                loss = loss_fn(model(input_ids=ids, attention_mask=mask).logits,
                               labels) / GRAD_ACCUM
            scaler.scale(loss).backward()
            total_loss += loss.item() * GRAD_ACCUM
            if (step + 1) % GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
        print(f"  [seed={seed}] epoch {epoch+1}/{EPOCHS}  "
              f"loss={total_loss/len(loader):.4f}")
    return model


@torch.no_grad()
def predict_one_model(model, texts):
    model.eval()
    all_probs = []
    for text in texts:
        wins = tokenise_sliding_window(text)
        window_probs = []
        for w in wins:
            ids  = w["input_ids"].to(DEVICE)
            mask = w["attention_mask"].to(DEVICE)
            with autocast():
                logits = model(input_ids=ids, attention_mask=mask).logits
            window_probs.append(torch.softmax(logits, dim=-1).cpu())
        all_probs.append(torch.stack(window_probs).mean(0))
    return torch.stack(all_probs).squeeze(1)


def ensemble_predict(models, texts):
    all_probs = [predict_one_model(m, texts) for m in models]
    return torch.stack(all_probs).mean(0).argmax(dim=-1).numpy()


if __name__ == "__main__":
    train_data   = load_train_data()
    test_texts   = load_test_texts()
    y_true_1     = read_task1_labels("/content/task1.txt")
    gold_pairs_2 = read_task2_labels("/content/task2.txt")

    for subtask in [1, 2]:
        print(f"\n{'='*60}\nSubtask {subtask}\n{'='*60}")
        models = []
        for s in SEEDS:
            print(f"\nTraining seed {s}...")
            models.append(train_one(s, subtask, train_data))

        texts  = test_texts[:len(y_true_1)] if subtask == 1 else test_texts[:len(gold_pairs_2)]
        y_pred = ensemble_predict(models, texts)

        if subtask == 1:
            n = min(len(y_true_1), len(y_pred))
            print(classification_report(
                y_true_1[:n], y_pred[:n],
                target_names=CLARITY_LABELS,
                labels=list(range(3)),
                digits=3, zero_division=0,
            ))
        else:
            n      = min(len(gold_pairs_2), len(y_pred))
            y_gold = resolve_gold_labels(y_pred[:n], gold_pairs_2[:n])
            print(classification_report(
                y_gold, y_pred[:n],
                target_names=EVASION_LABELS,
                labels=list(range(9)),
                digits=3, zero_division=0,
            ))

        for m in models:
            m.cpu()
        del models
        torch.cuda.empty_cache()
