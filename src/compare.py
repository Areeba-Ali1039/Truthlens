# Roll No. 62 - compare dummy, classical baseline and fine-tuned language model
# on VALIDATION data. Run after baseline.py and finetune.py.
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import *

base = json.load(open(RESULTS / "baseline_val_metrics.json"))
ft = json.load(open(RESULTS / "finetune_val_metrics.json"))

rows = [base["dummy"], base["logreg"], ft]
table = pd.DataFrame(rows)[["model", "precision", "recall", "f1", "roc_auc", "train_seconds"]]
print(table.round(3).to_string(index=False))
table.to_csv(RESULTS / "comparison_val.csv", index=False)

ax = table.set_index("model")[["precision", "recall", "f1", "roc_auc"]].plot.bar(figsize=(8, 5))
ax.set_title("Roll 62 - validation scores: dummy vs classical vs fine-tuned LM")
ax.set_ylabel("score")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(RESULTS / "comparison_val.png", dpi=150)
