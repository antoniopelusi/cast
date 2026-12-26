<div align="center">
<table>
  <tr>
    <td align="center" valign="middle">
      <h3>
          <img src="logo.svg" height="20" align="absmiddle"> CAST
      </h3>
      <sub><code><b>C</b>haracter-<b>A</b>waiting <b>S</b>mall <b>T</b>ransformer</code></sub>
      <br><br>
    </td>
  </tr>
</table>

<br>

<b>A 100M-parameter model: a small English base model with no identity, built to be cast into a role through fine-tuning.</b><br>
Trained from scratch in two stages on text, stories and conversations.

<h3><a href="https://antoniopelusi.github.io/cast/">Try the chat: it runs entirely in your browser →</a></h3>

<a href="https://huggingface.co/antoniopelusi/cast"><b>Model</b></a> · <a href="https://huggingface.co/datasets/antoniopelusi/cast-dataset"><b>Dataset</b></a>

Base model: 224 MB (F16); runs locally with <code>ollama run antoniopelusi/cast</code>.<br>
Character models: about 64 MB each (Q4_0).<br>

<br>

</div>

CAST is a GPT-style language model written in PyTorch. It reads **text**, split into tokens by a byte-level BPE tokenizer, and it is trained on millions of records with a single objective: **given the tokens so far, predict the next token.** A chat template turns a conversation into one sequence, so the same model can answer a user message.

Everything is here: the data pipeline, the model, the training loop and the export to a GGUF file that Ollama runs.

## Contents

1. [Architecture](#architecture)
2. [Quick start](#quick-start)
3. [Training](#training)
4. [Results](#results)
5. [Configuration](#configuration)
6. [Project structure](#project-structure)

---

## Architecture

### The idea

A conversation is written with a chat template: `<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi!<|im_end|>\n`. The model treats **each token as one unit**, like a word in a sentence. Its input is that sequence and for **every position** it outputs a score for each of the 8,192 possible next tokens. The highest score is the token it thinks is most likely.

The data flows through four stages:

1. **Embedding**: every token becomes a vector of 768 numbers.
2. **14 identical Blocks**: the vectors are refined Block after Block (each Block is one layer). Each Block lets every token look at the previous tokens (**attention**) and then thinks about what it found (**feed-forward network**).
3. **Final LayerNorm**: puts the numbers back on a stable scale.
4. **Output head**: turns each vector back into 8,192 scores, one per token.

### Numbers at a glance

| Setting | Value | Meaning |
|---|---|---|
| Vocabulary `V` | 8,192 | 8,189 BPE tokens + `<\|pad\|>`, `<\|im_start\|>`, `<\|im_end\|>` (already a multiple of 64, which is faster on a GPU) |
| Hidden size `d` | 768 | length of the vector that represents each token |
| Layers `L` | 14 | number of identical Blocks stacked in a row. One layer = one Block (`ln1`, attention, `ln2`, feed-forward) |
| Attention heads | 12 per layer | every Block has its own 12 heads of 64 dimensions each (12 × 64 = 768), so 168 heads in the whole model |
| Feed-forward width | 3,072 | 4 × 768 |
| Context length | 1,472 | maximum number of tokens the model sees (885 of 8.1 million conversations in stage 1 and 25 of 1.7 million in stage 2 are longer and are dropped) |
| Biases, dropout | none | no bias in the linear layers (`qkv`, `proj`, `ff_in`, `ff_out`) and no dropout. The LayerNorms keep their `β` shift, which is already counted in the parameters |

**Total: 105,426,432 parameters** (a parameter is one learned number, also called a weight).

```
N = V·d  +  L · (12·d² + 4·d)  +  2·d
  = 6,291,456  +  14 · 7,080,960  +  1,536
  = 105,426,432
```

Here `V·d` is the token embedding (`V` = 8,192, `d` = 768), `12·d²` is the attention (`4·d²`: `qkv` `3·d²` + `proj` `d²`) plus the feed-forward (`8·d²`: `ff_in` `4·d²` + `ff_out` `4·d²`), `4·d` is the two LayerNorms of a Block (`ln1`, `ln2`, each `2·d` for `γ` and `β`), `L` = 14 is the number of Blocks, and the final `2·d` is `ln_f`.

**Why no biases.** `qkv` and `ff_in` read the output of a LayerNorm, which already has a learned shift `β` that moves the input of the layer, so a bias would mostly repeat it. In `proj` and `ff_out` a bias would add the same constant vector to every token of the residual stream, something the model can already encode in the token embeddings. In total the biases would be only 96,768 parameters (0.09% of the model) plus one more tensor to store and read at every step, with no expected gain.

### Where the parameters are

All percentages in this table are relative to the whole model (105,426,432). The rows follow the same numbering as the diagram and the sections below.

| Part | How many | Parameters (each) | Parameters (total) | % of the model |
|---|---|---|---|---|
| 1. Token embedding `tok_emb` | 1 | 6,291,456 | 6,291,456 | 5.968% |
| 2. Block | 14 | 7,080,960 | 99,133,440 | 94.031% |
| &nbsp;&nbsp;&nbsp;2.1 LayerNorm `ln1` | 14 | 1,536 | 21,504 | 0.020% |
| &nbsp;&nbsp;&nbsp;2.2 Attention | 14 | 2,359,296 | 33,030,144 | 31.330% |
| &nbsp;&nbsp;&nbsp;2.3 LayerNorm `ln2` | 14 | 1,536 | 21,504 | 0.020% |
| &nbsp;&nbsp;&nbsp;2.4 Feed-forward | 14 | 4,718,592 | 66,060,288 | 62.660% |
| 3. Final LayerNorm `ln_f` | 1 | 1,536 | 1,536 | 0.001% |
| 4. Output head | 1 | 0 (shares `tok_emb`) | 0 | 0% |
| **Total** | | | **105,426,432** | **100%** |

Percentages are rounded to three decimals, so a sum can differ from its total by 0.001%.

### Architecture diagram

The diagram follows the sections below, top to bottom. Every box shows its parameters and its share of the model. Inside the Block each box shows two percentages: relative to **one Block** (7,080,960 parameters) and relative to **the whole model** (the 14 Blocks together).

```mermaid
flowchart TB
    IN["INPUT<br/>token ids: t1, t2, ... tn<br/>0 parameters"]
    EMB["1. TOKEN EMBEDDING tok_emb<br/>8,192 x 768<br/>6,291,456 parameters<br/>5.968% of the model"]
    IN --> EMB

    subgraph BLOCK["2. BLOCK, repeated 14 times: 7,080,960 parameters each (6.716% of the model), 99,133,440 in total (94.031% of the model)"]
        direction TB
        X0(("x"))
        LN1["2.1 LayerNorm ln1<br/>1,536 parameters<br/>0.022% of the block<br/>0.020% of the model (x14)"]

        subgraph ATT["2.2 MULTI-HEAD SELF-ATTENTION: 2,359,296 parameters, 33.319% of the block, 31.330% of the model (x14)"]
            direction TB
            QKV["qkv: Linear 768 to 2,304<br/>1,769,472 parameters<br/>24.989% of the block<br/>23.498% of the model (x14)<br/>split into Q, K, V: 12 heads x 64"]
            ROPE["RoPE on Q and K<br/>0 parameters"]
            SDPA["Causal attention<br/>softmax of Q.K / sqrt 64, times V<br/>0 parameters"]
            PROJ["proj: Linear 768 to 768<br/>589,824 parameters<br/>8.330% of the block<br/>7.833% of the model (x14)"]
            QKV --> ROPE --> SDPA --> PROJ
        end

        ADD1(("+<br/>residual"))
        LN2["2.3 LayerNorm ln2<br/>1,536 parameters<br/>0.022% of the block<br/>0.020% of the model (x14)"]

        subgraph MLP["2.4 FEED-FORWARD NETWORK: 4,718,592 parameters, 66.638% of the block, 62.660% of the model (x14)"]
            direction TB
            FFIN["ff_in: Linear 768 to 3,072<br/>2,359,296 parameters<br/>33.319% of the block<br/>31.330% of the model (x14)"]
            GELU["GELU activation<br/>0 parameters"]
            FFOUT["ff_out: Linear 3,072 to 768<br/>2,359,296 parameters<br/>33.319% of the block<br/>31.330% of the model (x14)"]
            FFIN --> GELU --> FFOUT
        end

        ADD2(("+<br/>residual"))

        X0 --> LN1 --> QKV
        PROJ --> ADD1
        X0 --> ADD1
        ADD1 --> LN2 --> FFIN
        FFOUT --> ADD2
        ADD1 --> ADD2
    end

    LNF["3. FINAL LayerNorm ln_f<br/>1,536 parameters<br/>0.001% of the model"]
    HEAD["4. OUTPUT HEAD<br/>tok_emb transposed: 768 to 8,192<br/>0 extra parameters (weight tying)"]
    OUT["OUTPUT<br/>8,192 scores, one per token<br/>the best one is the next token"]

    EMB --> X0
    ADD2 --> LNF --> HEAD --> OUT
```

For the detailed view, with the 12 attention heads drawn separately (Q, K and V of every head), the exact tensor names, shapes and parameter counts, see the **[weight structure diagram (SVG)](utils/cast_weights.svg)**. It is generated from `model/cast-F16.gguf` by [`utils/cast_weights.py`](utils/cast_weights.py).

### 1. Token embedding

**What it is.** A lookup table with one row for each of the 8,192 tokens. Each row is a vector of 768 numbers that the model learns during training. When the token ` story` arrives, the model replaces it with its row.

| | |
|---|---|
| Shape | 8,192 × 768 |
| Parameters | 6,291,456 |
| Share of the model | 5.968% |

### 2. The Block (×14)

**What it is.** The part that does the thinking. There are 14 Blocks with the same structure but different weights, stacked one after the other: the output of one is the input of the next.

Each Block has the same four steps, in this order. Two ideas are used throughout:

- **Residual connection** (`+` in the diagram): a step does not replace its input, it **adds** its result to it, `x = x + step(x)`. This keeps information flowing through the 14 Blocks and makes training stable. It has no parameters.
- **Pre-LayerNorm**: before each step the vector is normalized (mean 0, spread 1), so numbers do not grow out of control.

| Block part | Parameters | % of one Block | % of the model (×14) |
|---|---|---|---|
| 2.1 LayerNorm `ln1` | 1,536 | 0.022% | 0.020% |
| 2.2 Attention | 2,359,296 | 33.319% | 31.330% |
| 2.3 LayerNorm `ln2` | 1,536 | 0.022% | 0.020% |
| 2.4 Feed-forward | 4,718,592 | 66.638% | 62.660% |
| **One Block** | **7,080,960** | **100%** | **6.716%** (each) |
| **14 Blocks** | **99,133,440** | | **94.031%** |

#### 2.1 LayerNorm `ln1`

**What it is.** Normalizes the 768 numbers of each token, then rescales them with two learned vectors: `γ` (scale) and `β` (shift).

| | |
|---|---|
| Parameters | 2 × 768 = 1,536 |
| Share of one Block | 0.022% |
| Share of the model | 0.020% for the 14 Blocks |

#### 2.2 Multi-head self-attention

**What it is.** The step that lets each token **look at all the previous tokens** and decide which ones matter. For example, a pronoun can attend to the noun it refers to. Every Block has its own attention with 12 heads (the heads of different Blocks do not share weights), so the model has 14 × 12 = 168 heads. It works in four parts:

| Part | What it does | Shape | Parameters | % of one Block | % of the model (×14) |
|---|---|---|---|---|---|
| `qkv` | One linear layer that produces, for each token, a **Query** ("what am I looking for?"), a **Key** ("what do I contain?") and a **Value** ("what do I give if chosen?"). They are split into 12 heads of 64 numbers, so each head can look for a different kind of relation | 768 × 2,304 | 1,769,472 | 24.989% | 23.498% |
| RoPE | **Rotary position encoding**: rotates Q and K by an angle that depends on the position, so the model knows the order of the tokens. It is a formula, not learned | none | 0 | 0% | 0% |
| Causal attention | Each token compares its Query with the Keys of itself and of **earlier** tokens only (it can never see the future), turns the similarities into weights that sum to 1 (softmax), and takes the weighted mix of the Values | none | 0 | 0% | 0% |
| `proj` | Merges the 12 heads back into a single vector of 768 numbers | 768 × 768 | 589,824 | 8.330% | 7.833% |
| **Attention total** | | | **2,359,296** | **33.319%** | **31.330%** |

#### 2.3 LayerNorm `ln2`

**What it is.** The same operation as `ln1`, applied before the feed-forward network, with its own `γ` and `β`.

| | |
|---|---|
| Parameters | 2 × 768 = 1,536 |
| Share of one Block | 0.022% |
| Share of the model | 0.020% for the 14 Blocks |

#### 2.4 Feed-forward network (MLP)

**What it is.** If attention is where tokens **exchange information**, the feed-forward network is where each token **processes** what it collected, on its own. It is two linear transformations with a non-linear function in the middle: the vector is expanded to 4 times its size (more room to compute), passed through GELU, and compressed back.

| Part | What it does | Shape | Parameters | % of one Block | % of the model (×14) |
|---|---|---|---|---|---|
| `ff_in` | Expands each token from 768 to 3,072 numbers | 768 × 3,072 | 2,359,296 | 33.319% | 31.330% |
| GELU | Smooth non-linear function. Without it two linear layers would collapse into one and the network could only learn straight-line relations | none | 0 | 0% | 0% |
| `ff_out` | Compresses each token from 3,072 back to 768 numbers | 3,072 × 768 | 2,359,296 | 33.319% | 31.330% |
| **Feed-forward total** | | | **4,718,592** | **66.638%** | **62.660%** |

### 3. Final LayerNorm `ln_f`

**What it is.** A last LayerNorm applied after the 14 Blocks and before the output, to give the output head a well-scaled vector.

| | |
|---|---|
| Parameters | 2 × 768 = 1,536 |
| Share of the model | 0.001% |

### 4. Output head

**What it is.** The step that turns the final vector of each position (768 numbers) into **8,192 scores**, one per token. It does not have its own weights: it reuses the **transposed embedding matrix** (this trick is called **weight tying**). The same table that turns a token into a vector is used to turn a vector back into a token, which saves 6.3M parameters.

| | |
|---|---|
| Shape | 768 × 8,192 (the transposed `tok_emb`) |
| Extra parameters | 0 |
| Output | 8,192 scores (logits) for every position |

The scores are turned into probabilities with a softmax. During training they are compared with the token that really came next; when generating, a token is chosen from them.

### What is not a parameter

- **RoPE tables**: precomputed `cos` and `sin` values (1,472 × 64 each), fixed and never trained.
- **There is no position embedding table**: positions are handled entirely by RoPE.

### How the weights are initialized

All weight matrices start as random numbers with standard deviation 0.02 (GPT-2 style). The two linear layers that write into the residual stream (`proj` and `ff_out`) start 1/√(2·14) times smaller, so that 14 stacked Blocks do not make the signal grow at the start.

---

## Quick start

```bash
ollama run antoniopelusi/cast
```

The weight matrices are stored in the GGUF file as float16 (the LayerNorm vectors as float32) and Ollama does not quantize it. The chat template, the stop token (`<|im_end|>`) and the tokenizer are inside the GGUF, so nothing else is needed.

To train it from scratch:

```bash
make setup              # creates .venv with Python 3.13.15 and installs requirements.txt
./cast.py --train      # trains both stages and writes the model/ folder
```

> Requires [`uv`](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.13.15 in `.venv`.

The two stage files are downloaded from the Hub on the first run. Training needs a CUDA GPU (about 34 GB of peak memory with the default settings) and refuses to run if `model/` already exists. The `model/` folder is ready to be uploaded as the root of the Hub repository.

To fine-tune the base model into a character:

```bash
./cast.py --finetune characters/newton.json   # writes model/cast-Q4_0_newton.gguf
```

The character file is downloaded from the `characters/` folder of the dataset repository. The starting weights are `model/cast-F16.gguf`, which is downloaded there from the published model if it does not exist. The loss is computed only on the replies of the character, and the saved weights are those with the lowest validation loss. The settings are in the `finetune` section of `config.json`.

### Character models

Nine characters are available: `beethoven`, `caesar`, `cleopatra`, `hermione`, `martin_luther_king`, `newton`, `socrates`, `spartacus`, `voldemort`. Training runs in full precision, and the only file written is the model quantized to **Q4_0**:

| Model | File | Weight matrices | Size |
|---|---|---|---|
| Base | `cast-F16.gguf` | float16 | 224 MB |
| Character | `cast-Q4_0_<character>.gguf` | Q4_0, about 4.5 bits per weight | about 64 MB |

In Q4_0 the weights are stored in blocks of 32 values, 4 bits each plus one scale per block; the LayerNorm vectors and biases stay in float32. The quantization needs no extra tool or setting. The character models are licensed CC BY-NC 4.0, as part of their training data is. Each one is an Ollama tag with the name of the character:

**Beethoven**

```bash
ollama run antoniopelusi/cast:beethoven
```

**Caesar**

```bash
ollama run antoniopelusi/cast:caesar
```

**Cleopatra**

```bash
ollama run antoniopelusi/cast:cleopatra
```

**Hermione**

```bash
ollama run antoniopelusi/cast:hermione
```

**Martin Luther King**

```bash
ollama run antoniopelusi/cast:martin_luther_king
```

**Newton**

```bash
ollama run antoniopelusi/cast:newton
```

**Socrates**

```bash
ollama run antoniopelusi/cast:socrates
```

**Spartacus**

```bash
ollama run antoniopelusi/cast:spartacus
```

**Voldemort**

```bash
ollama run antoniopelusi/cast:voldemort
```

To use the model with Hugging Face Transformers, convert the GGUF file once:

```bash
uv run utils/cast_hf.py
```

It writes `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` into `model/`, next to the GGUF file. Run it again after retraining.

---

## Training

### Data

The dataset is the Hub repository [`antoniopelusi/cast-dataset`](https://huggingface.co/datasets/antoniopelusi/cast-dataset): two files, one per stage, with one record per line. Each record is a conversation (`user` and `assistant` messages) with a `source`, and each file has a `train` and a `val` split, already built. Sources, cleaning and composition are described in the dataset card on the Hub.

At the start of training the code turns the records into tokens:

- **Tokenizer.** A byte-level BPE with 8,192 tokens, learned on the messages of the first 100,000 `train` records of stage 1 (the file is shuffled, so they are a fair sample). Byte-level means any text can be written, with no unknown token. It is stored inside the GGUF file.
- **Special tokens.** `<|pad|>` is 0, `<|im_start|>` is 1 and `<|im_end|>` is 2, the first ids of the vocabulary. They do not appear in the text the tokenizer learns from. `<|im_end|>` ends every message, so it is also what the model writes to stop.
- **Chat template.** Every message becomes `<|im_start|>role\ncontent<|im_end|>\n` (ChatML), and a conversation is the concatenation of its messages. The same template is stored in the GGUF file. The loss is computed on the whole conversation, user messages included.
- **One conversation per row.** A training sequence is one conversation. There is no packing of several conversations into one sequence, no cross-conversation attention and no cut fragments. Conversations longer than `context_len` are dropped (885 in stage 1 and 25 in stage 2, validation excluded). All tokens live in one flat `uint16` array, with the start and length of each conversation.
- **Two stages.** The `train` and `val` splits of `stage1.json` and `stage2.json` give four pools: `stage1`, `stage2`, `stage1_val`, `stage2_val`. About 0.5% of each source is held out as validation, and the split is stored in the files. The result, after dropping the conversations longer than `context_len`:

  | | Training conversations | Training tokens | Validation conversations |
  |---|---|---|---|
  | Stage 1 | 8,132,498 | 4,136M | 40,058 |
  | Stage 2 | 1,666,218 | 461M | 40,113 |

- **Batching.** Conversations are grouped by length into buckets of 16 tokens and each bucket is cut into micro-batches of `micro_tokens // width` conversations (at most `micro_tokens` padded tokens). The order of conversations and of micro-batches is reshuffled every epoch. Each conversation is right-padded with `<|pad|>` to the bucket width. The input is the sequence without its last token and the target is the sequence without its first token, so every position predicts the next token; padding is ignored by the loss. Padding stays under 3%.

### Method

- **Two stages, one model.** The same weights are trained first on stage 1 (text, stories and some conversations), then on stage 2 (mostly conversations, with a small replay of text and stories so they are not forgotten). Stage 1 learns the language; stage 2 moves the model towards conversation. Each stage builds a fresh AdamW optimizer and its own schedule, and its step counter restarts from zero.
- **Optimizer.** AdamW with betas (0.9, 0.95), weight decay 0.1 on matrices only (the embedding included, the LayerNorm parameters excluded), gradient clipping at 1.0. Learning rate 6e-4 in stage 1 and 8e-5 in stage 2, 2 and 3 epochs.
- **Schedule.** The learning rate is set at every step: linear warmup over `warmup_ratio` of the stage's steps (3% and 5%), then a cosine decay to 0.1 × the peak. There are 16,086 steps per epoch in stage 1 (32,172 in total, 965 of warmup) and 1,822 in stage 2 (5,466 in total, 273 of warmup); the few micro-batches left over at the end of an epoch are dropped.
- **One optimizer step.** `batch_tokens` / `micro_tokens` = 4 micro-batches of up to 65,536 padded tokens per step (gradient accumulation). The loss is the sum of the cross-entropy (computed on float32 logits) over all real target tokens, divided by the number of real target tokens of the whole step, so every token weighs the same whatever the length of its conversation.
- **Precision and speed.** bfloat16 autocast with fp32 master weights, and the model is compiled with `torch.compile`.
- **Monitoring.** Every line of the log starts with the time. Training lines look like `stage1 ep 1/2 step 100/32172 lr 6.22e-05 mem 34.3 GB train_loss 7.1374 grad 3.35`: `mem` is the peak GPU memory, `train_loss` and `grad` are the averages of the loss and of the gradient norm before clipping since the previous report (at most 100 steps; the window restarts at the beginning of each epoch). Four times per epoch (the last one at the end of the epoch) a line reports `eval_train_loss` (a fixed random subset of the training conversations, the same size as the validation set) and `eval_val_loss` (the held-out conversations), computed without gradients on the same weights. A validation loss that stops falling or rises while the training loss keeps falling marks the onset of overfitting. The complete log of the training run of the published model is available in this repository as `training.log`.
- **No early stopping.** The final weights are those of the last step of stage 2.
- **No dropout.** Dropout fights overfitting, and here there is little to fight: the model has 100M parameters and stage 1 alone has 4.1 billion tokens of training text, seen 2 times, and at the end of stage 1 the gap between validation and training loss is only 0.06 (see `training.log`). Weight decay (0.1) is enough as regularization. Dropout would add noise to the gradient and slow convergence, in a setting where the model is limited by how much it can learn, not by memorization.

### Output

Training writes the folder `model/`:

| File | Content |
|---|---|
| `cast-F16.gguf` | the weights (matrices in float16, the rest in float32), with tokenizer, chat template and stop token inside |
| `Modelfile` | one line, `FROM ./cast-F16.gguf`, to publish the model in the Ollama registry |

Each fine-tuning run adds one `cast-Q4_0_<character>.gguf` to the same folder.

The architecture is exactly GPT-NeoX (pre-LayerNorm, full RoPE, GELU, tied embeddings), which llama.cpp and Ollama already support, so no conversion is needed. The only difference is that GPT-NeoX always has biases in the attention and MLP layers: they are written as zeros.

---

## Results

| Metric | Value |
|---|---|
| Validation loss, end of stage 1 (text, stories and some conversations) | 2.113 |
| Validation loss, end of stage 2 (mostly conversations) | 2.164 |

The final loss corresponds to a perplexity of about 8.7 equally likely tokens per position. In stage 1 the validation loss decreased throughout (2.492 at the first evaluation, 2.113 at the end) and at the end the gap between validation and training loss (measured on the subset) is 0.06. In stage 2 the validation loss rose slightly (between 2.128 and 2.164 over the 12 evaluations), while the training loss decreased (1.077 to 0.977). The gap at the end of stage 2 is not an overfitting measure: about 94% of the stage 2 training records are conversations from `soda` and `smol-magpie-ultra-short`, while its validation set has the composition of stage 1 (about 34% `fineweb`, 21% `cosmopedia-v2`, 17% `soda`), so the two losses are measured on different mixes of data. The validation loss measures how well the model predicts held-out conversations, not how well it answers.

---

## Configuration

Every setting worth changing lives in `config.json`:

| Section | Keys |
|---|---|
| `model` | `d_model`, `n_layers`, `context_len` |
| `data` | `vocab_size`, `tokenizer_records` |
| `train` | `seed`, `batch_tokens`, `micro_tokens`, `weight_decay` |
| `stage1`, `stage2` | `epochs`, `lr`, `warmup_ratio` |
| `finetune` | `seed`, `epochs`, `lr`, `warmup_ratio`, `batch_tokens`, `micro_tokens`, `weight_decay`, `evals_per_epoch` |

Fixed in code: head dimension 64 (so `n_heads = d_model / 64`), feed-forward width `4 * d_model`, RoPE base 10000, AdamW betas (0.9, 0.95), gradient clipping 1.0, final learning rate `0.1 * lr`, buckets of 16 tokens, 4 evaluations per epoch, a log line every 100 steps. `batch_tokens` is the number of (padded) tokens per optimizer step. `micro_tokens` is the number per forward pass and only affects memory and speed.

Checked when the program starts: `d_model` is a multiple of 64, `vocab_size` fits in 16 bits, `micro_tokens` divides `batch_tokens` and is at least `context_len`, `context_len` is a multiple of 16.

---

## Project structure

```
.
├── cast.py                 entry point: --train, --finetune
├── config.json             all tunable settings
├── requirements.in         direct dependencies
├── requirements.txt        pinned dependencies, compiled from requirements.in
├── Makefile                setup, reset_venv, lock, format
├── training.log            complete log of the training run of the published model
├── logo.svg                project logo
├── LICENSE, NOTICE         license and attributions
├── CITATION.cff            citation metadata
├── cast/
│   ├── config.py           loads config.json; constants, output folder, device
│   ├── model.py            the architecture (this README) and the GGUF export (F16 or Q4_0)
│   ├── data.py             dataset download, tokenizer, chat template, length-bucketed batching
│   ├── train.py            two-stage training loop
│   ├── finetune.py         character fine-tuning from the base GGUF, Q4_0 output
│   └── util.py             logging, CUDA environment, GPU selection
└── utils/
    ├── cast_hf.py          converts the GGUF to the Transformers format
    ├── cast_weights.py     draws the weight structure of the model as an SVG (reads the GGUF)
    └── cast_weights.svg    the generated diagram
```

Suggested reading order: `model.py` (about 150 lines, the whole architecture), then `data.py`, and finally `train.py`.

---

<p align="center">
  &copy; Antonio Pelusi
</p>
