# Roll No. 62 - TruthLens project settings (shared by all scripts)
from pathlib import Path

ROLL_NO = 62
SEED = ROLL_NO            # used as random_state everywhere

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
for p in (MODELS, RESULTS):
    p.mkdir(exist_ok=True)

RAW_RESPONSES = DATA / "response.jsonl"
RAW_SOURCES = DATA / "source_info.jsonl"
TRAIN_CSV = DATA / "train.csv"
VAL_CSV = DATA / "val.csv"
TEST_CSV = DATA / "test_SEALED.csv"     # do NOT open until Task 9
TEST_HASH = DATA / "test_SEALED.sha256"

# Which numeric engineered features the classical model uses
NUM_FEATURES = [
    "ref_words", "resp_words", "resp_sentences", "avg_word_len",
    "tfidf_cosine", "jaccard", "unsupported_ratio", "len_ratio",
    "ref_numbers", "resp_numbers", "number_mismatch", "year_mismatch",
    "negation_mismatch",
]
