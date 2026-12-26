#!/usr/bin/env -S uv run --script
# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "gguf==0.19.0",
#     "numpy",
#     "torch",
#     "transformers==5.12.1",
# ]
# ///
"""
Convert model/cast-F16.gguf to the Hugging Face Transformers format.

Writes the config, safetensors weights, tokenizer and chat template next to the GGUF
file, so that the same folder loads with `from_pretrained`. Run it from any folder with
`uv run utils/cast_hf.py`.
"""

from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
SRC = MODEL_DIR / "cast-F16.gguf"

HEAD_DIM = 64

LAYER_NAMES = {
    "attn_norm": "input_layernorm",
    "attn_qkv": "attention.query_key_value",
    "attn_output": "attention.dense",
    "ffn_norm": "post_attention_layernorm",
    "ffn_up": "mlp.dense_h_to_4h",
    "ffn_down": "mlp.dense_4h_to_h",
}


def field(reader, key):
    """
    Read one metadata value from the GGUF file.

    Returns a Python scalar, string or list, depending on the stored type.
    """
    return reader.fields[key].contents()


def interleave_heads(tensor, n_heads):
    """
    Reorder the fused qkv rows from [Q | K | V] to the GPT-NeoX layout of Transformers.

    Transformers expects [Q, K, V] of the first head, then of the second head, and so
    on. Works on both the weight matrix and the bias vector.
    """
    rest = tensor.shape[1:]
    heads = tensor.reshape(3, n_heads, HEAD_DIM, *rest)
    return heads.transpose(0, 1).reshape(3 * n_heads * HEAD_DIM, *rest)


def build_model(reader):
    """
    Create a GPTNeoXForCausalLM holding the weights of the GGUF file.

    Loading is strict: a missing or unexpected tensor raises an error.
    """
    d = field(reader, "gptneox.embedding_length")
    n_layers = field(reader, "gptneox.block_count")
    n_heads = field(reader, "gptneox.attention.head_count")
    end = field(reader, "tokenizer.ggml.eos_token_id")
    pad = field(reader, "tokenizer.ggml.padding_token_id")
    config = GPTNeoXConfig(
        vocab_size=len(field(reader, "tokenizer.ggml.tokens")),
        hidden_size=d,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        intermediate_size=field(reader, "gptneox.feed_forward_length"),
        max_position_embeddings=field(reader, "gptneox.context_length"),
        layer_norm_eps=float(field(reader, "gptneox.attention.layer_norm_epsilon")),
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(field(reader, "gptneox.rope.freq_base")),
            "partial_rotary_factor": 1.0,
        },
        hidden_act="gelu",
        use_parallel_residual=False,
        tie_word_embeddings=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        bos_token_id=None,
        eos_token_id=end,
        pad_token_id=pad,
    )

    tensors = {t.name: torch.from_numpy(np.array(t.data)) for t in reader.tensors}
    for name, tensor in tensors.items():
        shape = next(t.shape for t in reader.tensors if t.name == name)
        tensors[name] = tensor.reshape([int(x) for x in reversed(shape)])

    state = {
        "gpt_neox.embed_in.weight": tensors["token_embd.weight"],
        "embed_out.weight": tensors["output.weight"],
        "gpt_neox.final_layer_norm.weight": tensors["output_norm.weight"],
        "gpt_neox.final_layer_norm.bias": tensors["output_norm.bias"],
    }
    for i in range(n_layers):
        for src, dst in LAYER_NAMES.items():
            for kind in ("weight", "bias"):
                tensor = tensors[f"blk.{i}.{src}.{kind}"]
                if src == "attn_qkv":
                    tensor = interleave_heads(tensor, n_heads)
                state[f"gpt_neox.layers.{i}.{dst}.{kind}"] = tensor

    model = GPTNeoXForCausalLM(config)
    model.load_state_dict(state, strict=True)
    return model.half().eval()


def build_tokenizer(reader):
    """
    Rebuild the byte-level BPE tokenizer and chat template stored in the GGUF file.

    Uses the vocabulary and merges as they are, so token ids match the original ones.
    """
    tokens = field(reader, "tokenizer.ggml.tokens")
    merges = [tuple(m.split(" ")) for m in field(reader, "tokenizer.ggml.merges")]
    vocab = {token: i for i, token in enumerate(tokens)}
    special = [
        field(reader, "tokenizer.ggml.padding_token_id"),
        vocab["<|im_start|>"],
        field(reader, "tokenizer.ggml.eos_token_id"),
    ]
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([tokens[i] for i in special])
    pad, _, end = (tokens[i] for i in special)
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token=pad,
        eos_token=end,
        model_max_length=field(reader, "gptneox.context_length"),
        clean_up_tokenization_spaces=False,
        chat_template=field(reader, "tokenizer.chat_template"),
    )


def main():
    """
    Convert the GGUF file and write the Transformers files into the model folder.

    The GGUF file itself is only read.
    """
    reader = GGUFReader(SRC)
    build_model(reader).save_pretrained(MODEL_DIR)
    build_tokenizer(reader).save_pretrained(MODEL_DIR)
    print(f"Transformers files written to {MODEL_DIR}")


if __name__ == "__main__":
    main()
