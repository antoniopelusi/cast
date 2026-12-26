import json
import os
import random
from types import SimpleNamespace

import torch

DATASET_ID = "antoniopelusi/cast-dataset"
MODEL_ID = "antoniopelusi/cast"
OUTPUT_DIR = "model"

PAD, START, END = 0, 1, 2
SPECIAL_TOKENS = {"<|pad|>": PAD, "<|im_start|>": START, "<|im_end|>": END}

HEAD_DIM = 64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "config.json")) as f:
    cfg = json.load(f, object_hook=lambda d: SimpleNamespace(**d))

assert cfg.model.d_model % HEAD_DIM == 0
assert cfg.data.vocab_size <= 2**16
assert cfg.train.batch_tokens % cfg.train.micro_tokens == 0
assert cfg.train.micro_tokens >= cfg.model.context_len
assert cfg.finetune.batch_tokens % cfg.finetune.micro_tokens == 0
assert cfg.finetune.micro_tokens >= cfg.model.context_len

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """
    Set random seeds across standard Python and PyTorch libraries for reproducibility.

    Passes the seed integer to random.seed and torch.manual_seed.
    """
    random.seed(seed)
    torch.manual_seed(seed)
