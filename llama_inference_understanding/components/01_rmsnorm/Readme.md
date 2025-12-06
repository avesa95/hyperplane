# RMSNorm - Root Mean Square Normalization

## 🎯 What is RMSNorm?

**RMSNorm** (Root Mean Square Layer Normalization) is a normalization technique used in Llama 2 models. It's a **simplified version of LayerNorm** that's faster and works just as well.

## 📐 The Math

### Formula:
```
RMS(x) = sqrt( (1/n) * Σ(x_i²) + ε )
y = (x / RMS(x)) ⊙ γ
```

Where:
- `x`: input vector of size `n`
- `RMS(x)`: root mean square of the input
- `ε`: small constant (1e-5) for numerical stability
- `γ` (gamma): learned scaling weights
- `⊙`: element-wise multiplication

### Step-by-Step:
1. **Square each element**: `x²`
2. **Calculate mean**: `mean(x²)`
3. **Add epsilon**: `mean(x²) + 1e-5`
4. **Take square root**: `sqrt(mean(x²) + 1e-5)`
5. **Divide input by RMS**: `x / RMS(x)`
6. **Scale by learned weights**: `(x / RMS(x)) * weight`

## 🤔 Why RMSNorm instead of LayerNorm?

### LayerNorm (used in GPT-2):
```python
mean = sum(x) / n
variance = sum((x - mean)²) / n
y = ((x - mean) / sqrt(variance + ε)) * γ + β
```
- Subtracts mean (centering)
- Normalizes by standard deviation
- Has both scale (γ) and bias (β) parameters

### RMSNorm (used in Llama 2):
```python
rms = sqrt(sum(x²) / n + ε)
y = (x / rms) * γ
```
- **No mean subtraction** - simpler!
- **No bias term** - fewer parameters
- **Faster** - fewer operations
- **Just as effective** in practice

## 📊 Example

Let's normalize a small vector:

```python
# Input
x = [1.0, 2.0, 3.0, 4.0]
weights = [1.0, 1.0, 1.0, 1.0]  # learned parameters

# Step 1: Square each element
x² = [1.0, 4.0, 9.0, 16.0]

# Step 2: Calculate mean
mean(x²) = (1 + 4 + 9 + 16) / 4 = 7.5

# Step 3: Add epsilon and take sqrt
RMS = sqrt(7.5 + 1e-5) ≈ 2.739

# Step 4: Normalize
x_norm = [1.0/2.739, 2.0/2.739, 3.0/2.739, 4.0/2.739]
       = [0.365, 0.730, 1.095, 1.460]

# Step 5: Scale by weights
output = [0.365 * 1.0, 0.730 * 1.0, 1.095 * 1.0, 1.460 * 1.0]
       = [0.365, 0.730, 1.095, 1.460]
```

## 🔍 Why Do We Need Normalization?

**Problem**: As signals propagate through deep networks, their magnitudes can explode or vanish.

**Solution**: Normalization keeps activations in a stable range:
- Makes training more stable
- Allows higher learning rates
- Reduces dependency on initialization
- Helps gradients flow better

## 🎨 Visual Intuition

```
Before RMSNorm:              After RMSNorm:
x = [100, 200, 300]         y = [0.365, 0.730, 1.095]
    (large values)              (normalized range)

This helps the next layer process the data more effectively!
```

## 📍 Where is RMSNorm Used in Llama 2?

RMSNorm appears **3 times per transformer layer**:

```
Transformer Layer:
    ├─ RMSNorm #1  ← Before attention
    ├─ Multi-Head Attention
    ├─ Residual Connection
    ├─ RMSNorm #2  ← Before FFN
    ├─ Feed-Forward Network
    ├─ Residual Connection
    └─ ...

Final RMSNorm  ← Before output projection
```

For the **stories15M model** (6 layers):
- 2 RMSNorms per layer × 6 layers = **12 RMSNorms**
- 1 final RMSNorm = **13 total**

## 💻 Implementation Details

### Memory Layout:
```
Input:  x       [dim] elements
Output: o       [dim] elements  
Weights: weight [dim] elements
```

All operations are **in-place** where possible for efficiency.

### Numerical Stability:
The epsilon (1e-5) prevents division by zero when all inputs are zero.

## 🚀 Performance

RMSNorm is **~5-10% faster** than LayerNorm because:
- No mean calculation
- No mean subtraction
- Fewer memory operations
- No bias term

## 📚 References

- [Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)](https://arxiv.org/abs/1910.07467)
- [Llama 2 Paper](https://arxiv.org/abs/2307.09288)
- Original implementation: [llama2.c](https://github.com/karpathy/llama2.c)

## ✅ Next Steps

After understanding RMSNorm, you'll implement:
1. **Softmax** - for attention weights
2. **Matrix Multiplication** - the core operation
3. **Multi-Head Attention** - using RMSNorm!
4. **Feed-Forward Network** - using RMSNorm!

---

**Now let's implement it in Cython!** 🔥