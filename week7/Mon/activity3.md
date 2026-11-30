# Shared Group Activity: One Question, One Transformer

**Complete together at your table (Themes A, B, C, and D).**  
This is a collaborative analysis and tracing activity.

**Standard reference prompt:**

```text
Question:        What is the capital of Finland?
Prompt sequence: what is the capital of finland?\n
Target answer:   Helsinki
```

*Note:* This target answer illustrates the theoretical autoregressive mechanism; trained checkpoints may produce different outputs. Assume the standard Tiny-2.1 baseline specifications throughout: `VOCAB=97`, `D=96`, `L=4`, `H=4`, `HID=256`.

---

## Activity 1 — Rebuild the Complete Pipeline

Open or print the **[blank pipeline diagram (SVG)](./img/round3_blank_pipeline.svg)**.

**Word Bank (place each concept in its correct numbered position):**

1. Token IDs
2. Token + position embeddings
3. Four Transformer blocks ($L=4$)
4. Final RMSNorm
5. 97 character logits
6. Last-position selection (`argmax`)
7. Append character or halt on newline

**Feedback loop:** after box 7 appends the chosen character, its ID is added to the token ID sequence (box 1) and the **entire extended string** is re-embedded at box 2. It is never fed directly into an intermediate Transformer block.

**Discussion prompt:** Why can the network process the entire prompt sequence in a single forward pass during training, yet must generate characters one at a time during inference?

_Table explanation:_

During training, the true next character at every position is already known, and the causal mask stops each position from seeing the future, so all positions can be computed and scored in parallel (one forward pass gives many training examples).

During inference, the next characters do not exist yet: each one is chosen from the previous step's output and appended, so character n+1 cannot be computed until character n has been generated.

---

## Activity 2 — Operations Inside a Single Transformer Block

Use the following architectural terms:  
**RMSNorm (`n1`) · Multi-head causal attention · First residual addition · RMSNorm (`n2`) · MLP (`f1 → ReLU → f2`) · Second residual addition**

List the operations in exact execution order:

| Step | Sublayer Operation | Architectural Purpose (one concise phrase) |
|:---:|---|---|
| **1** | RMSNorm (`n1`) | Standardize vector scale before attention |
| **2** | Multi-head causal attention | Gather relevant information from earlier positions only |
| **3** | First residual addition (`x_mid = x + attn_out`) | Preserve the original signal and keep a direct gradient path |
| **4** | RMSNorm (`n2`) | Standardize vector scale before the MLP |
| **5** | MLP (`f1 → ReLU → f2`) | Nonlinear transformation applied to each position independently |
| **6** | Second residual addition (`x_out = x_mid + mlp_out`) | Add the MLP update to the running representation |

**Structural Challenge:** Identify both residual shortcut paths. Why does the **second** residual connection add its update to the post-attention vector (`x_mid`) rather than resetting back to the block's initial input (`x`)?

_Table explanation:_

The two shortcut paths are `x → x_mid` (skipping around attention) and `x_mid → x_out` (skipping around the MLP).

The second one adds to `x_mid` because the residual stream is cumulative: each sublayer adds an update to the current state. `x_mid` already contains the attention update, so the MLP refines that. Adding back to `x` would discard what attention contributed.

---

## Activity 3 — Technical Verification Checks

Solve these check problems as a table without a calculator. Provide a brief mathematical or structural reason for each answer.

| Question | Answer & Technical Reason |
|---|---|
| **A.** What integer ID represents the prompt's trailing newline character (`\n`)? | **1** (assumed; verify against the tokenizer table). Newline is ASCII 10, so `ASCII − 30` would give −20, which is invalid. Since 97 = 95 printable characters (ASCII 32–126 → IDs 2–96) + 2 reserved IDs, newline most likely takes a reserved ID. |
| **B.** The ASCII code for lowercase `f` is 102. What is its Tiny-2.1 token ID? (`ID = ASCII − 30`) | **72**, because 102 − 30 = 72. |
| **C.** The character `n` appears twice in `finland`. Why are its combined embedding vectors non-identical? | Both share the same token embedding, but they sit at different positions, so the position embeddings added to them differ and the sums differ. Their later hidden states also diverge because the preceding context differs. |
| **D.** Four attention heads divide 96 feature dimensions equally. What is the feature width ($D_{head}$) per head? | **24**, because 96 / 4 = 24. |
| **E.** The MLP projects vectors from width 96 to `HID=256`. What dimension must $f_2$ project back to, and why? | **96**, so the MLP update can be added elementwise to the residual stream (`x_mid`, width 96) and the next block receives the width it expects. |
| **F.** Apply the ReLU activation function to the vector: `[2.0, -3.0, 0.5, -1.0]`. | **`[2.0, 0.0, 0.5, 0.0]`**, since ReLU(x) = max(0, x) keeps positives and zeroes negatives. |
| **G.** If a sublayer produces an update vector of all zeros, and the residual skip input value is `5.0`, what is the resulting output value? | **5.0**, since 5.0 + 0 = 5.0. The block passes its input through unchanged (identity). |
| **H.** Under causal masking, can a token at sequence index 2 attend to sequence index 3? Why or why not? | **No.** The mask sets scores for future positions to −∞, giving them softmax weight 0. Index 2 can attend only to indices 0, 1 and 2. This keeps training consistent with generation, where future characters do not exist. |
| **I.** Does passing a vector through RMSNorm change the factual information stored in the network weights? | **No.** RMSNorm only rescales activations during the forward pass; it does not modify the stored weights. |

---

## Activity 4 — Trace Single-Character Generation

Assume the network receives the prefix:

`what is the capital of finland?\n`

At the final prompt position, the output projection produces the following illustrative top logit values:

| Candidate Character | Logit Score |
|:---:|:---:|
| `H` | 2.1 |
| `P` | 1.3 |
| `\n` | 0.4 |

1. Which character is selected under **greedy decoding** (`argmax`)? **`H`** (highest logit, 2.1)
2. What is the exact extended sequence passed into the next forward pass? **`what is the capital of finland?\nH`**
3. What computational steps must the model execute to predict the subsequent character? **Convert the extended string to token IDs, add token + position embeddings, run all four Transformer blocks, apply the final RMSNorm, project to 97 logits, take the last position (now `H`), and apply `argmax`.**
4. The input prompt already contains a newline at the end. Why does this existing newline not terminate generation immediately? **It is part of the input, not a generated character. The halt rule checks only characters the model generates; the prompt's newline just marks the end of the question.**
5. What occurs when the model eventually emits a newly generated newline (`\n`) as its top prediction? **Generation halts; the newline signals the end of the answer.**

**Architectural prompt:** Why does the generation loop extract logits exclusively from the sequence's **final token position** instead of taking predictions from every position simultaneously?

_Table explanation:_

Only the final position has seen the whole prefix, and its logits predict the next character, which is not yet known. The other positions' logits predict characters we already have (the prompt's own next characters). Those are useful for the training loss but are wasted at inference.

---

## Activity 5 — Input Variation: Finland vs. France

Consider the modified prompt:

`what is the capital of france?\n`

Analyze the downstream impact:

1. Which specific input tokens and positional indices differ compared to the original prompt? **Indices 0–23 (`what is the capital of f`) are identical. From index 24 on they differ: `i n l a n d ? \n` (Finland, indices 24–31) vs `r a n c e ? \n` (France, indices 24–30). The France prompt is one character shorter (31 vs 32), so its `\n` is at index 30 instead of 31.**
2. Do the trained parameters (weights and biases) of the model change when the prompt changes? **No. Weights are fixed at inference; only the inputs change.**
3. Does the computation still execute the exact same sequence of embeddings, attention, RMSNorm, residuals, MLP, and logit projections? **Yes. The same operations run in the same order, with different numbers flowing through.**
4. What is the factually accurate next character? **`P` (for Paris)**
5. Is the model guaranteed to predict this correct character? Why or why not? **No. The model predicts from patterns learned in training, and a very small model (D=96) may not have stored this fact. Its output can also differ from the target if sampling is used instead of `argmax`.**

---

## Final Group Synthesis

Have each expert contribute **one clear sentence** to produce a unified technical description of the complete generation pipeline.

**Table Synthesis:**

The prompt is converted to token IDs, embedded together with position information, and passed through four Transformer blocks, each applying RMSNorm, causal multi-head attention, and an MLP with residual connections.

A final RMSNorm and output projection produce 97 logits per position, and only the last position's logits are used to choose the next character with `argmax`.

The chosen character is appended and the entire extended string is fed back in from the embedding stage, repeating until the model generates a newline.

**One unresolved question your table wants to investigate further:**

How does a tiny model like Tiny-2.1 store a fact such as "Finland → Helsinki" in its weights, and where in the network (attention or MLP) does that happen?

