# Understanding Llama 2 Inference: A Complete Walkthrough

**How does "Once upon a time" become a story?**

Let's follow the journey of text through the **stories15M** model, step by step.

---

## The Big Picture

```
INPUT TEXT
    ↓
[TOKENIZATION]      Split text into tokens
    ↓
[EMBEDDING]         Convert tokens to vectors
    ↓
[LAYER 1]          ┐
[LAYER 2]          │
[LAYER 3]          ├─ 6 Transformer Layers
[LAYER 4]          │  (The magic happens here!)
[LAYER 5]          │
[LAYER 6]          ┘
    ↓
[FINAL NORM]        One last normalization
    ↓
[OUTPUT PROJECTION] Convert back to vocabulary
    ↓
[SAMPLING]          Pick the next token
    ↓
OUTPUT TEXT
```

---

## Example: Let's Generate a Story!

### Input Prompt
```
"Once upon a time"
```

### Expected Output
```
"Once upon a time, there was a little girl named Lily..."
```

Let's see how the model does this!

---

## Step 1: Tokenization

**What happens:** Text → Token IDs

```
Input:  "Once upon a time"
         ↓
Tokens: [15496, 2501, 263, 931]
```

**Why?** Models don't understand text directly. They work with numbers!

**Details:**
- Vocabulary size: 32,000 tokens
- Each token is a piece of a word (like "Once", " upon", " a", " time")
- Special tokens: `<s>` (start) = 1, `</s>` (end) = 2

---

## Step 2: Token Embedding

**What happens:** Token IDs → Dense Vectors

```
Token ID: 15496
    ↓
Lookup in embedding table (32000 × 288)
    ↓
Vector: [0.23, -0.45, 0.12, ..., 0.67]  (288 dimensions)
```

**Tensor Shape:**
- Input: `[1]` - single token ID
- Output: `[288]` - embedding vector

**Why 288 dimensions?** 
This is the "hidden size" or model dimension. Each token is represented as a point in 288-dimensional space!

**What this represents:**
The embedding captures the "meaning" of the token - similar words have similar vectors.

---

## Step 3: Transformer Layers (x6)

This is where the magic happens! Each layer has two main parts:

### Part A: Multi-Head Attention

**Purpose:** Let the model "look at" previous tokens to understand context

```
Current token: "time"
Previous tokens: ["Once", "upon", "a"]

Question: "What tokens are relevant to understand 'time'?"
Answer: "Probably 'Once upon a' - this is the start of a story!"
```

#### Detailed Flow:

```
Input: x  [288]
    ↓
┌─────────────────────────────────┐
│ 1. RMSNorm                      │  ← We built this!
│    Normalize the input          │
└─────────────────────────────────┘
    ↓
    xb [288]  (normalized)
    ↓
┌─────────────────────────────────┐
│ 2. Compute Q, K, V              │
│    (Matrix multiplications)     │
│                                 │
│    Q = xb @ Wq  [288 × 288]    │  Query: "What am I looking for?"
│    K = xb @ Wk  [288 × 288]    │  Key: "What do I contain?"
│    V = xb @ Wv  [288 × 288]    │  Value: "What info do I have?"
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 3. Split into 6 Heads           │
│    Each head: [288] → [48]      │
│                                 │
│    Why? Allows model to focus   │
│    on different aspects         │
│    simultaneously               │
└─────────────────────────────────┘
    ↓
    For each head (parallel):
    ↓
┌─────────────────────────────────┐
│ 4. Apply RoPE                   │
│    (Rotary Position Encoding)   │
│                                 │
│    Adds position information    │
│    to Q and K                   │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 5. Attention Scores             │
│                                 │
│    scores = Q @ K^T             │
│    [current] @ [all previous]   │
│                                 │
│    Position 3 ("time"):         │
│    scores = [0.2, 0.5, 0.1, ?]  │
│              ↑    ↑    ↑        │
│           "Once" "upon" "a"     │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 6. Softmax                      │  ← We built this!
│    Convert scores to probs      │
│                                 │
│    probs = [0.24, 0.47, 0.29]   │
│    (sums to 1.0!)               │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 7. Weighted Sum                 │
│                                 │
│    output = Σ (prob[i] × V[i])  │
│                                 │
│    Combines previous tokens     │
│    weighted by attention        │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 8. Output Projection            │
│    Combine all 6 heads          │
│    output @ Wo                  │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 9. Residual Connection          │
│    x = x + attention_output     │
│    (Helps gradients flow)       │
└─────────────────────────────────┘
```

**Key Insight:** 
Attention lets the model decide "which previous tokens are important for understanding the current token?"

---

### Part B: Feed-Forward Network (FFN)

**Purpose:** Transform the representation, add non-linearity

```
Input: x  [288]  (with attention info)
    ↓
┌─────────────────────────────────┐
│ 1. RMSNorm                      │  ← We built this!
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 2. Expand (w1)                  │
│    [288] → [768]                │
│    (Make it bigger!)            │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 3. Gate (w3)                    │
│    [288] → [768]                │
│    (Parallel transformation)    │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 4. SwiGLU Activation            │
│    output = SiLU(w1) ⊙ w3       │
│                                 │
│    Non-linear transformation    │
│    (⊙ = element-wise multiply)  │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 5. Project Down (w2)            │
│    [768] → [288]                │
│    (Back to original size)      │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 6. Residual Connection          │
│    x = x + ffn_output           │
└─────────────────────────────────┘
```

**Why expand then shrink?**
- Expanding gives the network more "room to think"
- Like taking notes on a bigger whiteboard
- Then compress back to essential info

---

## Complete Layer Flow

```
┌─────────────────────────────────────────────────┐
│  INPUT: x [288]                                 │
│  Token representation from previous layer       │
└─────────────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────────────┐
│  ATTENTION BLOCK                                │
│  ┌──────────────────────────────────────────┐  │
│  │ RMSNorm                                  │  │
│  │ Multi-Head Attention (Q, K, V)           │  │
│  │   ├─ RoPE (position encoding)            │  │
│  │   ├─ Scores = Q @ K^T                    │  │
│  │   ├─ Softmax                             │  │
│  │   └─ Output = weights @ V                │  │
│  │ Output Projection                         │  │
│  │ Residual: x = x + attn_out                │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────────────┐
│  FFN BLOCK                                      │
│  ┌──────────────────────────────────────────┐  │
│  │ RMSNorm                                  │  │
│  │ Expand: [288] → [768]                    │  │
│  │ SwiGLU Activation                         │  │
│  │ Project: [768] → [288]                   │  │
│  │ Residual: x = x + ffn_out                 │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────────────┐
│  OUTPUT: x [288]                                │
│  Enhanced representation → next layer           │
└─────────────────────────────────────────────────┘
```

**This happens 6 times!** (6 layers in stories15M)

---

## Step 4: Final Processing

After all 6 layers:

```
┌─────────────────────────────────┐
│ Final RMSNorm                   │
│ (One last normalization)        │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ Output Projection               │
│ [288] → [32000]                 │
│                                 │
│ Project to vocabulary size      │
│ Each position = score for       │
│ that token                      │
└─────────────────────────────────┘
    ↓
    logits [32000]
    
Example scores:
  Token 15496 ("Once"):    0.2
  Token 727   ("there"):   2.1  ← High score!
  Token 471   ("was"):     1.8
  Token 263   ("a"):       1.5
  ...
  (32000 scores total)
```

---

## Step 5: Sampling

**What happens:** Pick the next token based on scores

### Option 1: Greedy (deterministic)
```python
next_token = argmax(logits)  # Pick highest score
```

### Option 2: Temperature Sampling (creative)
```python
probs = softmax(logits / temperature)  # Temperature = 0.8
next_token = sample(probs)  # Random choice weighted by probs
```

**Lower temperature (0.3-0.7):** More predictable, safe choices  
**Higher temperature (0.9-1.5):** More creative, diverse outputs

---

## Complete Generation Loop

```
1. Start with prompt: "Once upon a time"
   Tokens: [15496, 2501, 263, 931]
   
2. Generate token 5:
   ├─ Feed token 4 through model
   ├─ Get logits [32000]
   ├─ Sample → token 727 ("there")
   └─ Append to sequence
   
3. Generate token 6:
   ├─ Feed token 5 through model
   ├─ Get logits [32000]
   ├─ Sample → token 471 ("was")
   └─ Append to sequence

... repeat until:
   - Hit max length (256 tokens)
   - Generate </s> (end token)
   - User stops generation

Final output:
"Once upon a time, there was a little girl named Lily..."
```

---

## Visualization: Full Data Flow

```
"Once upon a time"  ← INPUT TEXT
         ↓
    [TOKENIZER]
         ↓
    [1, 15496, 2501, 263, 931]  ← TOKEN IDS
         ↓
   [EMBEDDING LOOKUP]
         ↓
   [[0.1, 0.2, ...],   ← 288-dim vectors
    [0.3, 0.1, ...],      (one per token)
    [0.2, 0.4, ...],
    ...]
         ↓
    ╔═══════════════════════════╗
    ║    TRANSFORMER LAYER 1    ║
    ║  ┌─────────────────────┐  ║
    ║  │  RMSNorm            │  ║
    ║  │  Attention          │  ║
    ║  │    - Softmax        │  ║
    ║  │  RMSNorm            │  ║
    ║  │  FFN                │  ║
    ║  └─────────────────────┘  ║
    ╚═══════════════════════════╝
         ↓
    [Layers 2-6 identical structure]
         ↓
    ╔═══════════════════════════╗
    ║    FINAL PROCESSING       ║
    ║  ┌─────────────────────┐  ║
    ║  │  RMSNorm            │  ║
    ║  │  Output Projection  │  ║
    ║  │  Sampling           │  ║
    ║  └─────────────────────┘  ║
    ╚═══════════════════════════╝
         ↓
    Next Token: 727 ("there")
         ↓
    "Once upon a time there"  ← OUTPUT
         ↓
    [REPEAT for next token]
```

---

## Tensor Shapes Throughout

Let's track the shapes as data flows (for position = 3):

| Step | Description | Shape | Notes |
|------|-------------|-------|-------|
| Input | Token ID | `[1]` | Single integer |
| Embedding | Vector lookup | `[288]` | Model dimension |
| **Layer 1-6** |
| ├─ Attention Input | After RMSNorm | `[288]` | Normalized |
| ├─ Q, K, V | Attention matrices | `[288]` each | One per head position |
| ├─ Split Heads | Per-head vectors | `[6, 48]` | 6 heads × 48 dims |
| ├─ Scores | Attention scores | `[6, seq_len]` | One score per position |
| ├─ Probs | After softmax | `[6, seq_len]` | Sums to 1! |
| ├─ Attention Out | Weighted values | `[288]` | Combined heads |
| ├─ FFN Hidden | Expanded | `[768]` | 768 = hidden_dim |
| └─ FFN Output | Projected | `[288]` | Back to model dim |
| **Final** |
| Final Norm | Normalized | `[288]` | |
| Logits | Vocabulary scores | `[32000]` | One per token |
| Probabilities | After softmax | `[32000]` | Sums to 1! |
| Next Token | Sampled | `[1]` | Single ID |

---

## Where Our Components Are Used

### RMSNorm (Component 01)
**Used:** 13 times per forward pass!
- Before each attention block (6 layers) = 6 times
- Before each FFN block (6 layers) = 6 times  
- Final normalization = 1 time
- **Total: 13 RMSNorm calls**

### Softmax (Component 02)
**Used:** 6 times per forward pass!
- Once per attention head... wait, 6 heads per layer × 6 layers = **36 times!**
- Plus once at the end for sampling = **37 total**
- **Most called operation!**

### Matrix Multiplication (Component 03 - Next!)
**Used:** ~100+ times per forward pass!
- Q, K, V projections (3 per layer × 6) = 18
- Attention output projection (1 per layer × 6) = 6
- FFN (3 per layer × 6) = 18
- Final output projection = 1
- **Total: 43+ major matmuls per token**
- **This is 90%+ of compute time!**

---

## Key Insights

### 1. **Everything is Matrix Operations**
At its core, the transformer is just:
- Matrix multiplications (Linear transformations)
- Softmax (Attention weights)
- Element-wise operations (Activations, residuals)
- Normalization (RMSNorm)

### 2. **Attention is the Core Innovation**
Traditional RNNs process sequentially. Transformers use attention to:
- Look at ALL previous tokens simultaneously
- Decide which ones matter for each position
- Create rich, context-aware representations

### 3. **Residual Connections are Critical**
```python
x = x + attention(x)  # Don't replace, ADD!
x = x + ffn(x)        # Keep original signal
```
This helps:
- Gradients flow during training
- Information propagate through layers
- Network learn easier

### 4. **Why 6 Layers?**
Each layer refines the representation:
- Layer 1: Basic patterns ("Once upon" = story start)
- Layer 2-3: Syntax, grammar
- Layer 4-5: Semantic meaning
- Layer 6: High-level concepts

### 5. **KV Cache (Not Shown Yet)**
In practice, we cache Key and Value tensors:
```
Position 0: Generate, cache K₀, V₀
Position 1: Generate, cache K₁, V₁, reuse K₀, V₀
Position 2: Generate, cache K₂, V₂, reuse K₀, K₁, V₀, V₁
...
```
This makes generation much faster!

---

## Summary: The Path Forward

Now you understand the full picture! Here's what we're building:

```
COMPLETE (2/7):
   01. RMSNorm    - Used 13 times per forward pass
   02. Softmax    - Used 37+ times per forward pass

NEXT (5/7):
   03. MatMul     - Used 43+ times (90% of compute!)
   04. Attention  - Combines Q, K, V, Softmax
   05. FFN        - SwiGLU activation + linear layers
   06. Layer      - Puts attention + FFN together  
   07. Inference  - The complete generation loop
```

---

## Ready to Continue?

Now that you understand:
- Where text enters and exits
- What each layer does
- How attention works
- Where our components fit
- Why matrix multiplication is next

**Let's build the computational workhorse: Matrix Multiplication!**

This is where 90% of the inference time is spent. Understanding it deeply is crucial for:
- Performance optimization
- Memory efficiency  
- Understanding modern AI hardware

---

**Questions?** Feel free to ask about any step in this flow!
