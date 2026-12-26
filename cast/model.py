import json

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from .config import DATASET_ID, END, HEAD_DIM, MODEL_ID, PAD, cfg
from .data import CHAT_TEMPLATE

FF_MULT = 4
ROPE_BASE = 10000.0


def rope_tables(max_len):
    """
    Precompute cosine and sine tables for Rotary Position Embeddings (RoPE).

    Calculates geometric frequency bands across head dimension pairs, multiplies
    them by position indices up to max_len, and returns cosine and sine angles.
    """
    inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
    angles = torch.cat([freqs, freqs], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """
    Rotate query or key vectors to inject relative positional information.

    Splits the last dimension into two halves, applies the 2D rotation formula
    [-x2, x1], and combines with cosine and sine tables matching the tensor dtype.
    """
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos + rotated * sin).type_as(x)


class Attention(nn.Module):
    """
    Multi-head causal self-attention layer with Rotary Position Embeddings.

    Projects inputs into Query, Key, and Value heads, rotates Q and K with RoPE,
    evaluates causal scaled dot-product attention, and projects heads back to d_model.
    """

    def __init__(self, d_model):
        super().__init__()
        self.n_heads = d_model // HEAD_DIM
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def project(self, x, cos, sin):
        """
        Project input representations into Query, Key, and Value heads with RoPE.

        Applies a linear layer to produce 3 * d_model features, reshapes into multiple
        heads of HEAD_DIM, and applies rotary embeddings to Q and K.
        """
        B, T, C = x.shape
        q, k, v = (
            t.view(B, T, self.n_heads, HEAD_DIM).transpose(1, 2)
            for t in self.qkv(x).split(C, dim=-1)
        )
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def merge(self, out):
        """
        Combine multi-head attention outputs into a single residual stream vector.

        Transposes and reshapes attention head outputs back into (batch, seq, d_model)
        and passes them through the output linear projection.
        """
        B, H, T, D = out.shape
        return self.proj(out.transpose(1, 2).reshape(B, T, H * D))

    def forward(self, x, cos, sin):
        """
        Compute causal self-attention across all tokens in parallel.

        Projects inputs into Q, K, and V heads, applies scaled dot-product attention
        with a causal mask, and merges output heads.
        """
        q, k, v = self.project(x, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.merge(out)


class Block(nn.Module):
    """
    Transformer decoder block with Pre-LayerNorm and residual connections.

    Normalizes inputs before self-attention and feed-forward sublayers, adding
    residual skip connections after each sublayer to preserve gradient flow.
    """

    def __init__(self, d_model):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Attention(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff_in = nn.Linear(d_model, FF_MULT * d_model, bias=False)
        self.ff_out = nn.Linear(FF_MULT * d_model, d_model, bias=False)

    def ff(self, x):
        """
        Execute the two-layer feed-forward network (MLP) on normalized representations.

        Expands token dimension by 4x with a linear layer, applies GELU activation,
        and projects features back to d_model with an output linear layer.
        """
        return self.ff_out(F.gelu(self.ff_in(x)))

    def forward(self, x, cos, sin):
        """
        Process a sequence through self-attention and feed-forward sublayers.

        Adds causal attention on ln1-normalized input to residual x, then adds
        feed-forward output on ln2-normalized input to the updated residual.
        """
        x = x + self.attn(self.ln1(x), cos, sin)
        return x + self.ff(self.ln2(x))


class CAST(nn.Module):
    """
    Autoregressive GPT-style Transformer for next-token prediction.

    Embeds token IDs, routes activations through stacked Transformer blocks with
    RoPE attention, applies final LayerNorm, and projects to logits via weight tying.
    """

    def __init__(self, vocab_size, d_model, n_layers, context_len):
        super().__init__()
        self.arch = dict(d_model=d_model, n_layers=n_layers, context_len=context_len)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        cos, sin = rope_tables(context_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.init_weights()

    def init_weights(self):
        """
        Initialize model parameters following GPT-2 scaling conventions.

        Samples linear and embedding weights from N(0, 0.02) and scales residual
        projections (proj, ff_out) down by 1/sqrt(2 * n_layers) to stabilize deep stacks.
        """
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        std = 0.02 / (2 * len(self.blocks)) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, std=std)
            nn.init.normal_(block.ff_out.weight, std=std)

    def forward(self, x):
        """
        Compute vocabulary logits for complete input token sequences.

        Slices RoPE tables to sequence length T, embeds input IDs, passes tokens
        through all Transformer blocks, normalizes with ln_f, and ties weights with tok_emb.
        """
        T = x.size(1)
        cos, sin = self.cos[:T], self.sin[:T]
        h = self.tok_emb(x)
        for block in self.blocks:
            h = block(h, cos, sin)
        return F.linear(self.ln_f(h), self.tok_emb.weight)


def save_gguf(
    model,
    tokenizer,
    path,
    name="CAST",
    description=(
        "A 100M-parameter model: a small English base model with no identity, "
        "built to be cast into a role through fine-tuning. Trained from scratch "
        "in two stages on text, stories and conversations."
    ),
    license="apache-2.0",
    q4=False,
):
    """
    Write the model as a GGUF file for llama.cpp and Ollama.

    The architecture is GPT-NeoX (pre-LayerNorm, sequential residual, full RoPE, GELU,
    tied embeddings), which llama.cpp already supports. The fused qkv rows stay
    [Q | K | V] (as in model.py), and the zero biases that GPT-NeoX requires are
    written explicitly. The tokenizer (byte-level BPE, "gpt-2" pre-tokenizer) and the
    chat template are stored in the file. Matrices are float16, or Q4_0 (blocks of 32
    values, 4 bits each) if q4 is set, and the rest float32.
    """
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    vocab_size, d = state["tok_emb.weight"].shape
    n_layers = model.arch["n_layers"]
    spec = json.loads(tokenizer.to_str())
    vocab = spec["model"]["vocab"]
    tokens = [""] * vocab_size
    types = [gguf.TokenType.UNUSED] * vocab_size
    for token, i in vocab.items():
        tokens[i], types[i] = token, gguf.TokenType.NORMAL
    for token in (t["content"] for t in spec["added_tokens"]):
        types[vocab[token]] = gguf.TokenType.CONTROL
    tokens = [t or f"[PAD{i}]" for i, t in enumerate(tokens)]
    merges = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]

    w = gguf.GGUFWriter(path, "gptneox")
    w.add_name(name)
    w.add_author("Antonio Pelusi")
    w.add_description(description)
    w.add_url(f"https://huggingface.co/{MODEL_ID}")
    w.add_license(license)
    w.add_languages(["en"])
    w.add_tags(["text-generation", "chat"])
    w.add_size_label("100M")
    w.add_dataset_count(1)
    w.add_dataset_name(0, DATASET_ID.split("/")[1])
    w.add_dataset_url(0, f"https://huggingface.co/datasets/{DATASET_ID}")
    w.add_file_type(
        gguf.LlamaFileType.MOSTLY_Q4_0 if q4 else gguf.LlamaFileType.MOSTLY_F16
    )
    w.add_context_length(model.arch["context_len"])
    w.add_embedding_length(d)
    w.add_block_count(n_layers)
    w.add_feed_forward_length(FF_MULT * d)
    w.add_head_count(d // HEAD_DIM)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_layer_norm_eps(1e-5)
    w.add_parallel_residual(False)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_eos_token_id(END)
    w.add_pad_token_id(PAD)
    w.add_add_bos_token(False)
    w.add_chat_template(CHAT_TEMPLATE)

    def add(name, tensor):
        if tensor.dim() != 2:
            w.add_tensor(name, tensor.float().numpy())
        elif q4:
            qtype = gguf.GGMLQuantizationType.Q4_0
            data = gguf.quants.quantize(tensor.half().float().numpy(), qtype)
            w.add_tensor(name, data, raw_dtype=qtype)
        else:
            w.add_tensor(name, tensor.half().numpy())

    add("token_embd.weight", state["tok_emb.weight"])
    add("output.weight", state["tok_emb.weight"])
    add("output_norm.weight", state["ln_f.weight"])
    add("output_norm.bias", state["ln_f.bias"])
    for i in range(n_layers):
        src, dst = f"blocks.{i}.", f"blk.{i}."
        add(dst + "attn_norm.weight", state[src + "ln1.weight"])
        add(dst + "attn_norm.bias", state[src + "ln1.bias"])
        add(dst + "attn_qkv.weight", state[src + "attn.qkv.weight"])
        add(dst + "attn_qkv.bias", torch.zeros(3 * d))
        add(dst + "attn_output.weight", state[src + "attn.proj.weight"])
        add(dst + "attn_output.bias", torch.zeros(d))
        add(dst + "ffn_norm.weight", state[src + "ln2.weight"])
        add(dst + "ffn_norm.bias", state[src + "ln2.bias"])
        add(dst + "ffn_up.weight", state[src + "ff_in.weight"])
        add(dst + "ffn_up.bias", torch.zeros(FF_MULT * d))
        add(dst + "ffn_down.weight", state[src + "ff_out.weight"])
        add(dst + "ffn_down.bias", torch.zeros(d))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def load_gguf(path):
    """
    Read a GGUF file written by save_gguf back into a CAST model and its tokenizer.

    The weights become float32 again. The GPT-NeoX zero biases and the second copy of
    the tied embedding are not needed. Loading is strict: the architecture in
    config.json must match the file.
    """
    reader = gguf.GGUFReader(path)

    def field(key):
        """
        Read one metadata value from the GGUF file.

        Returns a Python scalar, string or list, depending on the stored type.
        """
        return reader.fields[key].contents()

    tensors = {
        t.name: torch.from_numpy(np.array(t.data)).reshape(
            [int(x) for x in reversed(t.shape)]
        )
        for t in reader.tensors
    }
    state = {
        "tok_emb.weight": tensors["token_embd.weight"],
        "ln_f.weight": tensors["output_norm.weight"],
        "ln_f.bias": tensors["output_norm.bias"],
    }
    names = {
        "ln1.weight": "attn_norm.weight",
        "ln1.bias": "attn_norm.bias",
        "attn.qkv.weight": "attn_qkv.weight",
        "attn.proj.weight": "attn_output.weight",
        "ln2.weight": "ffn_norm.weight",
        "ln2.bias": "ffn_norm.bias",
        "ff_in.weight": "ffn_up.weight",
        "ff_out.weight": "ffn_down.weight",
    }
    for i in range(field("gptneox.block_count")):
        for dst, src in names.items():
            state[f"blocks.{i}.{dst}"] = tensors[f"blk.{i}.{src}"]

    tokens = field("tokenizer.ggml.tokens")
    vocab = {token: i for i, token in enumerate(tokens)}
    merges = [tuple(m.split(" ")) for m in field("tokenizer.ggml.merges")]
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(
        [tokens[PAD], tokens[vocab["<|im_start|>"]], tokens[END]]
    )

    model = CAST(len(tokens), **vars(cfg.model))
    model.load_state_dict(state, strict=True)
    return model, tokenizer
