import json
from collections import namedtuple
from itertools import islice

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import DATASET_ID, DEVICE, PAD, SPECIAL_TOKENS, cfg

CTX = cfg.model.context_len
BUCKET = 16
CHUNK = 10_000

assert CTX % BUCKET == 0

Pool = namedtuple("Pool", "tokens starts lens labels", defaults=[None])


CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def render(messages):
    """
    Write a conversation in the ChatML chat template.

    Each message becomes <|im_start|>role, newline, content, <|im_end|>, newline.
    """
    return "".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
    )


def read_records(stage):
    """
    Download <stage>.json from the Hub dataset and stream its (split, record) pairs.

    The file has one record per line between the lines '{"train":[', '],"val":[' and
    ']}', so it is read line by line.
    """
    split = None
    with open(hf_hub_download(DATASET_ID, f"{stage}.json", repo_type="dataset")) as f:
        for line in f:
            line = line.strip()
            if line == '{"train":[':
                split = "train"
            elif line == '],"val":[':
                split = "val"
            elif line == "]}":
                break
            else:
                yield split, json.loads(line.rstrip(","))


def load_data():
    """
    Train the tokenizer and tokenize both stages into training and validation pools.

    Learns a byte-level BPE on the messages of the first stage 1 train records, renders
    every conversation with the chat template, and keeps all token ids in one flat array
    per stage and split. Conversations longer than context_len are dropped.
    """
    records = (r for split, r in read_records("stage1") if split == "train")
    texts = (
        m["content"]
        for record in islice(records, cfg.data.tokenizer_records)
        for m in record["messages"]
    )
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.data.vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer)

    pools = {}
    for stage in ("stage1", "stage2"):
        ids = {"train": [], "val": []}
        records = read_records(stage)
        while chunk := list(islice(records, CHUNK)):
            encoded = tokenizer.encode_batch([render(r["messages"]) for _, r in chunk])
            for (split, _), enc in zip(chunk, encoded):
                if len(enc.ids) - 1 <= CTX:
                    ids[split].append(np.array(enc.ids, dtype=np.uint16))
        for split, key in (("train", stage), ("val", f"{stage}_val")):
            lens = np.array([len(x) for x in ids[split]])
            pools[key] = Pool(np.concatenate(ids[split]), np.cumsum(lens) - lens, lens)
    return tokenizer, pools


def plan(pool, rng, micro_tokens=None):
    """
    Plan a randomized schedule of micro-batches grouped into length buckets.

    Rounds conversation lengths up to multiples of BUCKET (16), slices each bucket into
    micro-batches of at most micro_tokens, and shuffles the chunk order.
    """
    x_len = pool.lens - 1
    width = -(-x_len // BUCKET) * BUCKET
    chunks = []
    for w in np.unique(width):
        seqs = rng.permutation(np.flatnonzero(width == w))
        size = (micro_tokens or cfg.train.micro_tokens) // w
        chunks += [(w, seqs[i : i + size]) for i in range(0, len(seqs), size)]
    return [chunks[i] for i in rng.permutation(len(chunks))]


def batches(pool, rng, micro_tokens=None):
    """
    Yield input and target token tensor batches for training or evaluation.

    Extracts conversation tokens for each planned chunk, right-pads sequences with PAD to
    bucket width, and returns offset input x and target y pairs on the active device.
    The targets come from pool.labels when the pool has them.
    """
    for w, seqs in plan(pool, rng, micro_tokens):
        cols = np.arange(w + 1)
        pos = pool.starts[seqs][:, None] + cols
        pos = np.minimum(pos, len(pool.tokens) - 1)
        pad = cols >= pool.lens[seqs][:, None]

        def window(flat):
            """
            Cut the planned conversations out of a flat id array, padded with PAD.

            Returns one row per conversation, as a tensor of the bucket width plus one.
            """
            seq = flat[pos].astype(np.int64)
            seq[pad] = PAD
            return torch.from_numpy(seq)

        seq = window(pool.tokens)
        target = seq if pool.labels is None else window(pool.labels)
        x, y = seq[:, :-1].contiguous(), target[:, 1:].contiguous()
        yield x.to(DEVICE), y.to(DEVICE)
