# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

"""
RMSNorm - Root Mean Square Layer Normalization

This is a simplified normalization technique used in Llama 2.
It's faster than LayerNorm while maintaining effectiveness.

Mathematical formula:
    RMS(x) = sqrt(mean(x²) + ε)
    output = (x / RMS(x)) * weight
"""

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport sqrtf
from libc.stdlib cimport malloc, free

# Type definitions for clarity
ctypedef float float32_t


cdef class RMSNorm:
    """
    RMSNorm layer implementation in Cython
    
    This normalizes the input by its Root Mean Square (RMS) value,
    then scales by learned weights.
    
    Parameters:
    -----------
    dim : int
        Dimension of the input vector
    eps : float
        Small constant for numerical stability (default: 1e-5)
    """
    
    cdef int dim
    cdef float eps
    cdef float[:] weights
    
    def __init__(self, int dim, float eps=1e-5):
        """
        Initialize RMSNorm layer
        
        Args:
            dim: Dimension of input vectors
            eps: Epsilon for numerical stability
        """
        self.dim = dim
        self.eps = eps
        # Initialize weights to 1.0 (identity transformation initially)
        self.weights = np.ones(dim, dtype=np.float32)
    
    def set_weights(self, np.ndarray[float32_t, ndim=1] weights):
        """
        Set the learned scaling weights
        
        Args:
            weights: NumPy array of shape (dim,)
        """
        if weights.shape[0] != self.dim:
            raise ValueError(f"Weight dimension {weights.shape[0]} doesn't match layer dimension {self.dim}")
        self.weights = weights
    
    @cython.boundscheck(False)
    @cython.wraparound(False)
    def forward(self, np.ndarray[float32_t, ndim=1] x):
        """
        Forward pass of RMSNorm
        
        Args:
            x: Input array of shape (dim,)
            
        Returns:
            Normalized and scaled output of shape (dim,)
        """
        if x.shape[0] != self.dim:
            raise ValueError(f"Input dimension {x.shape[0]} doesn't match layer dimension {self.dim}")
        
        # Allocate output array
        cdef np.ndarray[float32_t, ndim=1] output = np.zeros(self.dim, dtype=np.float32)
        
        # Call the low-level C function
        self._forward_c(&x[0], &output[0], &self.weights[0], self.dim, self.eps)
        
        return output
    
    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef void _forward_c(self, float32_t* x, float32_t* output, 
                        float32_t* weights, int dim, float eps) nogil:
        """
        Low-level C implementation of RMSNorm
        
        This is where the actual computation happens.
        The 'nogil' allows this to run without Python's GIL for better performance.
        
        Args:
            x: Input array pointer
            output: Output array pointer
            weights: Weight array pointer
            dim: Dimension
            eps: Epsilon value
        """
        cdef float ss = 0.0  # sum of squares
        cdef float rms       # root mean square
        cdef int i
        
        # Step 1: Calculate sum of squares
        # This computes: ss = x[0]² + x[1]² + ... + x[n-1]²
        for i in range(dim):
            ss += x[i] * x[i]
        
        # Step 2: Calculate RMS (Root Mean Square)
        # RMS = sqrt(mean(x²) + epsilon)
        #     = sqrt((ss / dim) + eps)
        ss = ss / dim           # mean of squares
        ss = ss + eps           # add epsilon for numerical stability
        rms = sqrtf(ss)         # take square root
        
        # Step 3: Normalize and scale
        # For each element:
        #   - Divide by RMS to normalize
        #   - Multiply by learned weight to scale
        # This gives: output[i] = (x[i] / rms) * weights[i]
        cdef float inv_rms = 1.0 / rms  # compute inverse once
        for i in range(dim):
            output[i] = (x[i] * inv_rms) * weights[i]


def rmsnorm_numpy(x, weights, eps=1e-5):
    """
    Reference NumPy implementation for testing
    
    This is a pure Python/NumPy version to verify correctness.
    It's slower but easier to understand.
    
    Args:
        x: Input array of shape (dim,)
        weights: Weight array of shape (dim,)
        eps: Epsilon for numerical stability
        
    Returns:
        Normalized output of shape (dim,)
    """
    # Calculate RMS
    rms = np.sqrt(np.mean(x**2) + eps)
    
    # Normalize and scale
    return (x / rms) * weights


# Standalone function version (alternative API)
@cython.boundscheck(False)
@cython.wraparound(False)
def rmsnorm(np.ndarray[float32_t, ndim=1] x, 
            np.ndarray[float32_t, ndim=1] weights,
            float eps=1e-5):
    """
    Standalone RMSNorm function
    
    This is a simpler API if you don't want to create a class instance.
    
    Args:
        x: Input array of shape (dim,)
        weights: Weight array of shape (dim,)
        eps: Epsilon for numerical stability
        
    Returns:
        Normalized output of shape (dim,)
    """
    cdef int dim = x.shape[0]
    if weights.shape[0] != dim:
        raise ValueError("Input and weight dimensions must match")
    
    cdef np.ndarray[float32_t, ndim=1] output = np.zeros(dim, dtype=np.float32)
    cdef float ss = 0.0
    cdef float rms
    cdef int i
    
    # Sum of squares
    for i in range(dim):
        ss += x[i] * x[i]
    
    # RMS calculation
    ss = ss / dim + eps
    rms = sqrtf(ss)
    
    # Normalize and scale
    cdef float inv_rms = 1.0 / rms
    for i in range(dim):
        output[i] = (x[i] * inv_rms) * weights[i]
    
    return output
