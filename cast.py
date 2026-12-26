#!/usr/bin/env -S ./.venv/bin/python -u
import argparse
import os

from cast.util import setup_cuda

setup_cuda()

import torch

from cast.config import OUTPUT_DIR

parser = argparse.ArgumentParser(prog="CAST")
mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument("--train", action="store_true", help="Train the model from scratch")
mode.add_argument(
    "--finetune",
    metavar="CHARACTER",
    help="Fine-tune the base model on a character, e.g. characters/newton.json",
)
args = parser.parse_args()

if args.train and os.path.exists(OUTPUT_DIR):
    parser.error(f"{OUTPUT_DIR} already exists. Remove it to retrain.")
if not torch.cuda.is_available():
    parser.error("Training requires a CUDA GPU.")

if args.train:
    from cast.train import run_train

    run_train()
else:
    from cast.finetune import run_finetune

    run_finetune(args.finetune)
