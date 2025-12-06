# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

"""
Softmax - Converting Scores to Probabilities

This implementation converts a vector of scores (logits) into a probability
distribution where all values are in [0,1] and sum to 1.

Mathematical formula:
    softmax(x_i) = exp(x_i - max(x)) / Σ exp(x_j - max(x))
    
The max subtraction is the "numerical stability trick" that prevents overflow.
"""

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport expf

# Type definitions
ctypedef float float32_t


cdef class Softmax:
    """
    Softmax layer implementation in Cython
    
    Converts scores to probabilities in-place (modifies the input array).
    Uses the max-subtraction trick for numerical stability.
    
    Note: Unlike RMSNorm, Softmax has no learnable parameters!
    It's a fixed function.
    """
    
    def __init__(self):
        """
        Initialize Softmax layer
        
        Softmax has no parameters - it's just a function!
        """
        pass
    
    @cython.boundscheck(False)
    @cython.wraparound(False)
    def forward(self, np.ndarray[float32_t, ndim=1] x):
        """
        Forward pass of Softmax
        
        Args:
            x: Input array of scores/logits, shape (n,)
            
        Returns:
            Probabilities (same array, modified in-place)
            
        Note: This modifies x in-place! If you need to preserve the
        original, pass a copy: softmax.forward(x.copy())
        """
        cdef int size = x.shape[0]
        
        # Call the low-level C function
        self._forward_c(&x[0], size)
        
        return x
    
    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef void _forward_c(self, float32_t* x, int size) nogil:
        """
        Low-level C implementation of Softmax
        
        This implements the numerically stable softmax:
        1. Find max value (prevents overflow)
        2. Subtract max and exponentiate
        3. Normalize by sum
        
        Args:
            x: Input/output array (modified in-place)
            size: Length of array
        """
        cdef float max_val
        cdef float sum_exp = 0.0
        cdef int i
        
        # STEP 1: Find the maximum value
        # This is the "numerical stability trick"
        # We'll subtract this from all values before exp()
        max_val = x[0]
        for i in range(1, size):
            if x[i] > max_val:
                max_val = x[i]
        
        # STEP 2: Exponentiate (with max subtraction) and sum
        # exp(x - max) instead of exp(x) prevents overflow
        # Mathematically equivalent but numerically stable!
        for i in range(size):
            x[i] = expf(x[i] - max_val)
            sum_exp += x[i]
        
        # STEP 3: Normalize to make probabilities sum to 1
        # Divide each value by the sum
        for i in range(size):
            x[i] = x[i] / sum_exp


def softmax_numpy(x):
    """
    Reference NumPy implementation for testing
    
    This is the "textbook" implementation using NumPy.
    It's slower but easier to understand and verify correctness.
    
    Args:
        x: Input array of scores, shape (n,)
        
    Returns:
        Probabilities, shape (n,)
    """
    # Subtract max for numerical stability
    x_shifted = x - np.max(x)
    
    # Exponentiate
    exp_x = np.exp(x_shifted)
    
    # Normalize
    return exp_x / np.sum(exp_x)


# Standalone function version (simpler API)
@cython.boundscheck(False)
@cython.wraparound(False)
def softmax(np.ndarray[float32_t, ndim=1] x, bint in_place=True):
    """
    Standalone Softmax function
    
    Converts scores to probabilities using the softmax function.
    
    Args:
        x: Input array of scores, shape (n,)
        in_place: If True, modifies x directly (faster).
                  If False, creates a copy (safer).
                  
    Returns:
        Probabilities (sum to 1), shape (n,)
        
    Example:
        >>> scores = np.array([2.0, 1.0, 0.1], dtype=np.float32)
        >>> probs = softmax(scores)
        >>> print(probs)
        [0.659 0.242 0.099]
        >>> print(np.sum(probs))
        1.0
    """
    cdef int size = x.shape[0]
    cdef np.ndarray[float32_t, ndim=1] output
    
    if in_place:
        output = x
    else:
        output = x.copy()
    
    cdef float max_val = output[0]
    cdef float sum_exp = 0.0
    cdef int i
    
    # Find max
    for i in range(1, size):
        if output[i] > max_val:
            max_val = output[i]
    
    # Exp and sum
    for i in range(size):
        output[i] = expf(output[i] - max_val)
        sum_exp += output[i]
    
    # Normalize
    for i in range(size):
        output[i] = output[i] / sum_exp
    
    return output


@cython.boundscheck(False)
@cython.wraparound(False)
def softmax_with_temperature(np.ndarray[float32_t, ndim=1] x, 
                             float temperature=1.0,
                             bint in_place=True):
    """
    Softmax with temperature parameter
    
    Temperature controls the "sharpness" of the distribution:
    - T → 0: Very sharp (picks one winner)
    - T = 1: Normal softmax
    - T → ∞: Uniform distribution
    
    Formula: softmax(x / T)
    
    Args:
        x: Input scores, shape (n,)
        temperature: Temperature parameter (T > 0)
        in_place: Whether to modify x in-place
        
    Returns:
        Temperature-adjusted probabilities, shape (n,)
        
    Example:
        >>> scores = np.array([3.0, 2.0, 1.0], dtype=np.float32)
        >>> 
        >>> # Low temperature (confident)
        >>> probs_low = softmax_with_temperature(scores, 0.5)
        >>> # [0.84, 0.14, 0.02]
        >>> 
        >>> # High temperature (uncertain)
        >>> probs_high = softmax_with_temperature(scores, 2.0)
        >>> # [0.47, 0.31, 0.22]
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    
    cdef int size = x.shape[0]
    cdef np.ndarray[float32_t, ndim=1] output
    
    if in_place:
        output = x
    else:
        output = x.copy()
    
    cdef float max_val = output[0]
    cdef float sum_exp = 0.0
    cdef int i
    cdef float scaled_val
    
    # Find max (after temperature scaling)
    for i in range(size):
        scaled_val = output[i] / temperature
        if i == 0 or scaled_val > max_val:
            max_val = scaled_val
    
    # Exp and sum (with temperature)
    for i in range(size):
        output[i] = expf(output[i] / temperature - max_val)
        sum_exp += output[i]
    
    # Normalize
    for i in range(size):
        output[i] = output[i] / sum_exp
    
    return output


@cython.boundscheck(False)
@cython.wraparound(False)
def log_softmax(np.ndarray[float32_t, ndim=1] x):
    """
    Log-Softmax: log(softmax(x))
    
    This is more numerically stable than computing softmax then taking log.
    Useful for computing log-probabilities (e.g., in cross-entropy loss).
    
    Formula: log(softmax(x_i)) = x_i - max(x) - log(Σ exp(x_j - max(x)))
    
    Args:
        x: Input scores, shape (n,)
        
    Returns:
        Log-probabilities, shape (n,)
    """
    cdef int size = x.shape[0]
    cdef np.ndarray[float32_t, ndim=1] output = x.copy()
    
    cdef float max_val = output[0]
    cdef float sum_exp = 0.0
    cdef int i
    
    # Find max
    for i in range(1, size):
        if output[i] > max_val:
            max_val = output[i]
    
    # Compute log-sum-exp
    for i in range(size):
        sum_exp += expf(output[i] - max_val)
    
    cdef float log_sum_exp = max_val + np.log(sum_exp)
    
    # Compute log-softmax
    for i in range(size):
        output[i] = output[i] - log_sum_exp
    
    return output
