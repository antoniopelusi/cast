import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .config import DEVICE, END, MODEL_ID, OUTPUT_DIR, PAD, cfg, set_seed
from .data import CTX, Pool, batches, plan, read_records, render
from .model import load_gguf, save_gguf
from .train import BETAS, GRAD_CLIP, MIN_LR_RATIO, evaluate, lm_loss, lr_at, status
from .util import log

BASE_FILE = "cast-F16.gguf"
LOG_INTERVAL = 10


def reply_labels(ids, header):
    """
    Keep as targets only the tokens of the assistant replies, <|im_end|> included.

    Every other position (user turns and chat template) becomes PAD, which the loss
    ignores. header is the token ids that open an assistant message.
    """
    labels = [PAD] * len(ids)
    for i in range(len(ids) - len(header) + 1):
        if ids[i : i + len(header)] == header:
            first = i + len(header)
            last = ids.index(END, first) + 1
            labels[first:last] = ids[first:last]
    return labels


def make_pool(tokenizer, records):
    """
    Tokenize conversations into one flat array of ids and one of targets.

    Conversations longer than context_len are dropped, as in pretraining.
    """
    header = tokenizer.encode("<|im_start|>assistant\n").ids
    encoded = tokenizer.encode_batch([render(r["messages"]) for r in records])
    ids = [e.ids for e in encoded if len(e.ids) - 1 <= CTX]
    lens = np.array([len(x) for x in ids])
    tokens = np.concatenate([np.array(x, dtype=np.uint16) for x in ids])
    labels = np.concatenate(
        [np.array(reply_labels(x, header), dtype=np.uint16) for x in ids]
    )
    return Pool(tokens, np.cumsum(lens) - lens, lens, labels)


def load_character(tokenizer, name):
    """
    Download characters/<name>.json and build its training and validation pools.

    Validation uses only the scenes: the identity records of the val split repeat
    replies that are also in train.
    """
    records = {"train": [], "val": []}
    for split, record in read_records(f"characters/{name}"):
        if split == "train" or record["source"] != "identity":
            records[split].append(record)
    return tuple(make_pool(tokenizer, records[k]) for k in ("train", "val"))


def train_character(raw, train, val):
    """
    Fine-tune the model on one character and keep the best weights on validation.

    Same optimizer and schedule as pretraining, with the settings of the finetune
    section of config.json. The model ends with the weights of the evaluation that had
    the lowest validation loss.
    """
    ft = cfg.finetune
    accum = ft.batch_tokens // ft.micro_tokens
    params = list(raw.parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in params if p.dim() >= 2],
                "weight_decay": ft.weight_decay,
            },
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=ft.lr,
        betas=BETAS,
        fused=True,
    )
    chunks = plan(train, np.random.default_rng(0), ft.micro_tokens)
    steps_per_epoch = len(chunks) // accum
    total = ft.epochs * steps_per_epoch
    warmup = max(1, round(total * ft.warmup_ratio))
    min_lr = ft.lr * MIN_LR_RATIO
    eval_steps = {
        steps_per_epoch * k // ft.evals_per_epoch
        for k in range(1, ft.evals_per_epoch + 1)
    }
    log(
        f"finetune: {len(train.lens):,} conversations,"
        f" {int((train.lens - 1).sum()):,} tokens,"
        f" {len(val.lens):,} validation conversations"
    )
    log(
        f"finetune: {ft.epochs} epochs x {steps_per_epoch:,} steps = {total:,} steps,"
        f" {warmup:,} warmup, lr {ft.lr:.0e}"
    )
    log(f"base model val_loss {evaluate(raw, val, ft.micro_tokens):.4f}")

    model = torch.compile(raw, dynamic=True)
    rng = np.random.default_rng(ft.seed)
    best_loss, best_step, best_state = float("inf"), 0, None
    step = 0
    for epoch in range(1, ft.epochs + 1):
        tag = f"finetune ep {epoch}/{ft.epochs}"
        epoch_batches = batches(train, rng, ft.micro_tokens)
        running, n_run = 0.0, 0
        for i in range(1, steps_per_epoch + 1):
            step += 1
            lr = lr_at(step, total, warmup, ft.lr, min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            micro_batches = [next(epoch_batches) for _ in range(accum)]
            n_tokens = sum((y != PAD).sum() for _, y in micro_batches)
            for x, y in micro_batches:
                loss = lm_loss(model, x, y) / n_tokens
                loss.backward()
                running += loss.item()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad()
            n_run += 1
            if step % LOG_INTERVAL == 0:
                log(
                    status(tag, step, total, lr) + f" train_loss {running / n_run:.4f}"
                )
                running, n_run = 0.0, 0
            if i in eval_steps:
                val_loss = evaluate(raw, val, ft.micro_tokens)
                log(status(tag, step, total, lr) + f" eval_val_loss {val_loss:.4f}")
                if val_loss < best_loss:
                    best_loss, best_step = val_loss, step
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in raw.state_dict().items()
                    }
    raw.load_state_dict(best_state)
    log(f"Best weights: step {best_step}/{total}, val_loss {best_loss:.4f}")


def run_finetune(character):
    """
    Fine-tune the base model on a character file and write only its GGUF file.

    character is a name or a path such as characters/newton.json. The file is always
    downloaded from the Hub dataset. The base weights are model/cast-F16.gguf, which is
    downloaded from the published model if it does not exist. The output is
    model/cast-Q4_0_<character>.gguf: the model is trained in full precision and only
    the saved file is quantized.
    """
    ft = cfg.finetune
    set_seed(ft.seed)
    name = Path(character).stem
    out = f"{OUTPUT_DIR}/cast-Q4_0_{name}.gguf"
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists. Remove it to fine-tune again.")

    base = f"{OUTPUT_DIR}/{BASE_FILE}"
    if not os.path.exists(base):
        log(f"{base} not found, downloading it from {MODEL_ID} ...")
        hf_hub_download(MODEL_ID, BASE_FILE, local_dir=OUTPUT_DIR)
    log(f"Base model: {base}")
    raw, tokenizer = load_gguf(base)
    raw.to(DEVICE)

    train, val = load_character(tokenizer, name)
    train_character(raw, train, val)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    title = name.replace("_", " ").title()
    save_gguf(
        raw,
        tokenizer,
        out,
        name=f"CAST {title}",
        description=f"CAST, a 100M-parameter model, fine-tuned to speak as {title}.",
        license="cc-by-nc-4.0",
        q4=True,
    )
    log(f"Fine-tuning complete: {out}")
