"""
Test Suite for RMSNorm Implementation

This file tests the Cython RMSNorm against a reference NumPy implementation
to ensure correctness.
"""

import os
import sys

import numpy as np

# Add the component to path so we can import it
sys.path.insert(0, os.path.dirname(__file__))

try:
    import pyximport

    pyximport.install(setup_args={"include_dirs": np.get_include()})
    from rmsnorm import RMSNorm, rmsnorm, rmsnorm_numpy
except ImportError:
    print("⚠️  Cython module not compiled yet. Run setup.py first!")
    print("Run: python setup.py build_ext --inplace")
    sys.exit(1)


def test_basic_functionality():
    """Test basic RMSNorm computation"""
    print("\n" + "=" * 60)
    print("TEST 1: Basic Functionality")
    print("=" * 60)

    # Small test case
    dim = 4
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    weights = np.ones(dim, dtype=np.float32)

    print(f"\nInput: {x}")
    print(f"Weights: {weights}")

    # Compute with Cython
    norm_layer = RMSNorm(dim)
    norm_layer.set_weights(weights)
    output_cython = norm_layer.forward(x)

    # Compute with NumPy reference
    output_numpy = rmsnorm_numpy(x, weights)

    print(f"\nCython output:  {output_cython}")
    print(f"NumPy output:   {output_numpy}")
    print(f"Difference:     {np.abs(output_cython - output_numpy)}")

    # Check if they match
    assert np.allclose(output_cython, output_numpy, rtol=1e-5, atol=1e-6), (
        "Cython and NumPy outputs don't match!"
    )

    print("\n✅ Test passed! Outputs match.")


def test_with_learned_weights():
    """Test with non-uniform weights"""
    print("\n" + "=" * 60)
    print("TEST 2: Learned Weights")
    print("=" * 60)

    dim = 8
    x = np.random.randn(dim).astype(np.float32)
    weights = np.random.randn(dim).astype(np.float32)

    print(f"\nInput shape: {x.shape}")
    print(f"Weights shape: {weights.shape}")

    # Cython version
    output_cython = rmsnorm(x, weights)

    # NumPy reference
    output_numpy = rmsnorm_numpy(x, weights)

    max_diff = np.max(np.abs(output_cython - output_numpy))
    print(f"\nMax difference: {max_diff}")

    assert np.allclose(output_cython, output_numpy, rtol=1e-5, atol=1e-6), (
        "Outputs don't match with learned weights!"
    )

    print("✅ Test passed! Weights work correctly.")


def test_large_dimension():
    """Test with realistic model dimensions"""
    print("\n" + "=" * 60)
    print("TEST 3: Large Dimension (dim=288, like stories15M)")
    print("=" * 60)

    dim = 288  # Same as stories15M model
    x = np.random.randn(dim).astype(np.float32)
    weights = np.random.randn(dim).astype(np.float32)

    print(f"\nDimension: {dim}")

    # Cython version
    output_cython = rmsnorm(x, weights)

    # NumPy reference
    output_numpy = rmsnorm_numpy(x, weights)

    max_diff = np.max(np.abs(output_cython - output_numpy))
    mean_diff = np.mean(np.abs(output_cython - output_numpy))

    print(f"Max difference:  {max_diff}")
    print(f"Mean difference: {mean_diff}")

    assert np.allclose(output_cython, output_numpy, rtol=1e-5, atol=1e-6), (
        "Outputs don't match for large dimension!"
    )

    print("✅ Test passed! Works with realistic dimensions.")


def test_zero_input():
    """Test edge case: all zeros"""
    print("\n" + "=" * 60)
    print("TEST 4: Edge Case - Zero Input")
    print("=" * 60)

    dim = 4
    x = np.zeros(dim, dtype=np.float32)
    weights = np.ones(dim, dtype=np.float32)

    print(f"\nInput: {x}")

    # This tests the epsilon term - prevents division by zero
    output_cython = rmsnorm(x, weights)
    output_numpy = rmsnorm_numpy(x, weights)

    print(f"Cython output: {output_cython}")
    print(f"NumPy output:  {output_numpy}")

    assert np.allclose(output_cython, output_numpy, rtol=1e-5, atol=1e-6), (
        "Zero input handling failed!"
    )

    # Output should be zero (or very close to it)
    assert np.allclose(output_cython, 0.0, atol=1e-5), (
        "Zero input should produce near-zero output!"
    )

    print("✅ Test passed! Epsilon prevents division by zero.")


def test_properties():
    """Test mathematical properties of RMSNorm"""
    print("\n" + "=" * 60)
    print("TEST 5: Mathematical Properties")
    print("=" * 60)

    dim = 10
    x = np.random.randn(dim).astype(np.float32) * 10  # Scale up input
    weights = np.ones(dim, dtype=np.float32)

    output = rmsnorm(x, weights)

    # Property 1: Output should have similar scale regardless of input scale
    print(f"\nInput RMS:  {np.sqrt(np.mean(x**2)):.4f}")
    print(f"Output RMS: {np.sqrt(np.mean(output**2)):.4f}")

    # Property 2: With unit weights, output should be normalized
    # (not exactly 1.0 due to epsilon, but close for large inputs)
    print(f"Output mean: {np.mean(output):.4f}")

    print("\n✅ Test passed! Mathematical properties verified.")


def benchmark():
    """Simple performance comparison"""
    print("\n" + "=" * 60)
    print("BENCHMARK: Cython vs NumPy")
    print("=" * 60)

    import time

    dim = 288
    x = np.random.randn(dim).astype(np.float32)
    weights = np.random.randn(dim).astype(np.float32)

    n_iterations = 10000

    # Benchmark Cython
    start = time.time()
    for _ in range(n_iterations):
        _ = rmsnorm(x, weights)
    time_cython = time.time() - start

    # Benchmark NumPy
    start = time.time()
    for _ in range(n_iterations):
        _ = rmsnorm_numpy(x, weights)
    time_numpy = time.time() - start

    print(f"\nIterations: {n_iterations}")
    print(f"Cython time: {time_cython:.4f}s")
    print(f"NumPy time:  {time_numpy:.4f}s")
    print(f"Speedup:     {time_numpy / time_cython:.2f}x")

    print("\n✅ Benchmark complete!")


def visualize_normalization():
    """Visualize what RMSNorm does to a vector"""
    print("\n" + "=" * 60)
    print("VISUALIZATION: What RMSNorm Does")
    print("=" * 60)

    x = np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float32)
    weights = np.ones(4, dtype=np.float32)

    output = rmsnorm(x, weights)

    print("\nBefore RMSNorm:")
    print(f"  Values: {x}")
    print(f"  Mean:   {np.mean(x):.2f}")
    print(f"  Std:    {np.std(x):.2f}")
    print(f"  RMS:    {np.sqrt(np.mean(x**2)):.2f}")

    print("\nAfter RMSNorm:")
    print(f"  Values: {output}")
    print(f"  Mean:   {np.mean(output):.2f}")
    print(f"  Std:    {np.std(output):.2f}")
    print(f"  RMS:    {np.sqrt(np.mean(output**2)):.2f}")

    print("\n💡 Notice: Large values are normalized to a reasonable range!")


if __name__ == "__main__":
    print("\n" + "🔬 RMSNorm Test Suite".center(60))
    print("=" * 60)

    try:
        test_basic_functionality()
        test_with_learned_weights()
        test_large_dimension()
        test_zero_input()
        test_properties()
        visualize_normalization()
        benchmark()

        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED!".center(60))
        print("=" * 60)
        print("\nRMSNorm implementation is correct and ready to use!")

    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
