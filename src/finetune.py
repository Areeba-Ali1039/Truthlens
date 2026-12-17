# Roll No. 62 - Task 8 extension: fine-tune a small pre-trained language model
# on the RAGTruth hallucination labels, then compare with the classical baseline.
#
# Normal run (laptop or Colab):
#   python src/finetune.py --model distilbert-base-uncased --max_len 384 --epochs 2 --train_n 4000
# Quick check that the code runs (no download, tiny random model, NOT real results):
#   python src/finetune.py --smoke
#
# Input to the model:  [CLS] response [SEP] reference [SEP]
# If the pair is too long, the longer of the two texts is trimmed first.
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from config import *

p = argparse.ArgumentParser()
p.add_argument("--model", default="distilbert-base-uncased")
p.add_argument("--max_len", type=int, default=384)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--train_n", type=int, default=4000, help="training rows to use (0 = all)")
p.add_argument("--val_n", type=int, default=0, help="validation rows to use (0 = all)")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

train = pd.read_csv(TRAIN_CSV)       # the sealed test file is never read here
val = pd.read_csv(VAL_CSV)
if args.smoke:
    args.train_n, args.val_n, args.epochs, args.max_len, args.batch = 200, 100, 1, 64, 16
if args.train_n:
    train = train.sample(n=min(args.train_n, len(train)), random_state=SEED)
if args.val_n:
    val = val.sample(n=min(args.val_n, len(val)), random_state=SEED)

# ---- tokenizer + model -----------------------------------------------------
if args.smoke:
    # tiny random BERT so the loop can be tested without internet
    from tokenizers import BertWordPieceTokenizer
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    texts = list(train["response"]) + list(train["reference"])
    wp = BertWordPieceTokenizer(lowercase=True)
    wp.train_from_iterator(texts, vocab_size=2000, min_frequency=2)
    wp.save_model(str(MODELS))
    tok = BertTokenizerFast(vocab_file=str(MODELS / "vocab.txt"), do_lower_case=True)
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=64, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=128, num_labels=2)
    model = BertForSequenceClassification(cfg)
else:
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
model.to(device)


class PairDataset(Dataset):
    def __init__(self, df):
        self.resp, self.ref, self.y = list(df["response"]), list(df["reference"]), list(df["label"])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.resp[i], self.ref[i], self.y[i]


def collate(batch):
    resp, ref, y = zip(*batch)
    enc = tok(list(resp), list(ref), truncation="longest_first", max_length=args.max_len,
              padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor(y)
    return enc


tr_loader = DataLoader(PairDataset(train), batch_size=args.batch, shuffle=True, collate_fn=collate)
va_loader = DataLoader(PairDataset(val), batch_size=args.batch * 2, collate_fn=collate)

# class weights, because hallucinated responses are the minority class
pos = train["label"].mean()
weights = torch.tensor([pos, 1 - pos], dtype=torch.float, device=device) * 2
loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
total_steps = len(tr_loader) * args.epochs
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)


def evaluate():
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for b in va_loader:
            b = {k: v.to(device) for k, v in b.items()}
            y = b.pop("labels")
            logits = model(**b).logits
            probs += torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
            ys += y.cpu().tolist()
    return np.array(ys), np.array(probs)


history = []
start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    running = 0.0
    for step, b in enumerate(tr_loader, 1):
        b = {k: v.to(device) for k, v in b.items()}
        y = b.pop("labels")
        loss = loss_fn(model(**b).logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        running += loss.item()
        if step % 20 == 0:
            print(f"epoch {epoch} step {step}/{len(tr_loader)} loss {running / step:.4f}")
    ys, probs = evaluate()
    pred = (probs >= 0.5).astype(int)
    row = {"epoch": epoch, "train_loss": running / len(tr_loader),
           "val_f1": f1_score(ys, pred, zero_division=0),
           "val_recall": recall_score(ys, pred, zero_division=0)}
    history.append(row)
    print(row)

seconds = time.time() - start
ys, probs = evaluate()
pred = (probs >= 0.5).astype(int)
out = {
    "model": f"finetuned_{args.model}" + ("_SMOKE_TEST_ONLY" if args.smoke else ""),
    "precision": precision_score(ys, pred, zero_division=0),
    "recall": recall_score(ys, pred, zero_division=0),
    "f1": f1_score(ys, pred, zero_division=0),
    "roc_auc": roc_auc_score(ys, probs),
    "tn_fp_fn_tp": confusion_matrix(ys, pred).ravel().tolist(),
    "train_seconds": round(seconds, 1),
    "device": device,
    "settings": vars(args),
    "history": history,
    "parameters": sum(p.numel() for p in model.parameters()),
}
print(json.dumps(out, indent=2))

tag = "finetune_smoke" if args.smoke else "finetune"
json.dump(out, open(RESULTS / f"{tag}_val_metrics.json", "w"), indent=2)
if not args.smoke:
    model.save_pretrained(MODELS / "finetuned_model")
    tok.save_pretrained(MODELS / "finetuned_model")
