"""
Test Suite for Softmax Implementation

This file tests the Cython Softmax against NumPy reference implementations.
"""

import os
import sys

import numpy as np

# Add the component to path
sys.path.insert(0, os.path.dirname(__file__))

try:
    import pyximport

    pyximport.install(setup_args={"include_dirs": np.get_include()})
    from softmax import (
        Softmax,
        log_softmax,
        softmax,
        softmax_numpy,
        softmax_with_temperature,
    )
except ImportError:
    print("⚠️  Cython module not compiled yet. Run setup.py first!")
    print("Run: python setup.py build_ext --inplace")
    sys.exit(1)


def test_basic_functionality():
    """Test basic softmax computation"""
    print("\n" + "=" * 60)
    print("TEST 1: Basic Functionality")
    print("=" * 60)

    # Simple test case
    x = np.array([2.0, 1.0, 0.1], dtype=np.float32)
    x_copy = x.copy()

    print(f"\nInput: {x}")

    # Compute with Cython
    output_cython = softmax(x_copy, in_place=False)

    # Compute with NumPy
    output_numpy = softmax_numpy(x)

    print(f"\nCython output: {output_cython}")
    print(f"NumPy output:  {output_numpy}")
    print(f"Difference:    {np.abs(output_cython - output_numpy)}")

    # Check if they match
    assert np.allclose(output_cython, output_numpy, rtol=1e-5, atol=1e-6), (
        "Cython and NumPy outputs don't match!"
    )

    # Check if sums to 1
    sum_prob = np.sum(output_cython)
    print(f"\nSum of probabilities: {sum_prob:.10f}")
    assert np.abs(sum_prob - 1.0) < 1e-6, (
        f"Probabilities don't sum to 1! Sum = {sum_prob}"
    )

    # Check range [0, 1]
    assert np.all(output_cython >= 0) and np.all(output_cython <= 1), (
        "Output values outside [0, 1] range!"
    )

    print("\n✅ Test passed! Basic softmax works correctly.")


def test_numerical_stability():
    """Test the max-subtraction trick prevents overflow"""
    print("\n" + "=" * 60)
    print("TEST 2: Numerical Stability")
    print("=" * 60)

    # Large values that would overflow without max subtraction
    x_large = np.array([1000.0, 999.0, 998.0], dtype=np.float32)

    print(f"\nInput (large values): {x_large}")
    print("Note: exp(1000) would overflow without max-subtraction trick!")

    # This should work fine with our stable implementation
    output = softmax(x_large, in_place=False)

    print(f"\nOutput: {output}")
    print(f"Sum: {np.sum(output):.10f}")

    # Should still be valid probabilities
    assert np.all(np.isfinite(output)), "Got inf/nan in output!"
    assert np.abs(np.sum(output) - 1.0) < 1e-5, "Sum not equal to 1!"

    # Largest value should have highest probability
    assert np.argmax(output) == 0, "Largest input should have highest probability!"

    print("\n✅ Test passed! Numerical stability maintained.")


def test_negative_values():
    """Test with negative scores"""
    print("\n" + "=" * 60)
    print("TEST 3: Negative Values")
    print("=" * 60)

    x = np.array([-1.0, -2.0, -3.0], dtype=np.float32)

    print(f"\nInput (negative): {x}")

    output_cython = softmax(x, in_place=False)
    output_numpy = softmax_numpy(x)

    print(f"Cython output: {output_cython}")
    print(f"NumPy output:  {output_numpy}")

    assert np.allclose(output_cython, output_numpy, rtol=1e-5), (
        "Failed with negative inputs!"
    )

    assert np.abs(np.sum(output_cython) - 1.0) < 1e-6, "Probabilities don't sum to 1!"

    print("\n✅ Test passed! Works with negative values.")


def test_attention_size():
    """Test with realistic attention sequence length"""
    print("\n" + "=" * 60)
    print("TEST 4: Attention Sequence Length (256)")
    print("=" * 60)

    # Typical attention scores for a sequence
    seq_len = 256
    x = np.random.randn(seq_len).astype(np.float32)

    print(f"\nSequence length: {seq_len}")
    print(f"Score range: [{np.min(x):.2f}, {np.max(x):.2f}]")

    output_cython = softmax(x, in_place=False)
    output_numpy = softmax_numpy(x)

    max_diff = np.max(np.abs(output_cython - output_numpy))
    print(f"\nMax difference: {max_diff}")
    print(f"Sum of probs: {np.sum(output_cython):.10f}")

    assert np.allclose(output_cython, output_numpy, rtol=1e-5), (
        "Failed for sequence length!"
    )

    assert np.abs(np.sum(output_cython) - 1.0) < 1e-5, "Probabilities don't sum to 1!"

    print("\n✅ Test passed! Works with attention-sized sequences.")


def test_uniform_input():
    """Test with all equal values (edge case)"""
    print("\n" + "=" * 60)
    print("TEST 5: Uniform Input (all equal)")
    print("=" * 60)

    x = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)

    print(f"\nInput (all equal): {x}")

    output = softmax(x, in_place=False)

    print(f"Output: {output}")

    # Should be uniform distribution
    expected = 0.25  # 1/4
    assert np.allclose(output, expected, rtol=1e-5), (
        "Uniform input should give uniform output!"
    )

    print(f"\nEach probability: {output[0]:.4f}")
    print(f"Expected: {expected:.4f}")

    print("\n✅ Test passed! Uniform input handled correctly.")


def test_temperature():
    """Test temperature parameter"""
    print("\n" + "=" * 60)
    print("TEST 6: Temperature Parameter")
    print("=" * 60)

    x = np.array([3.0, 2.0, 1.0], dtype=np.float32)

    print(f"\nInput scores: {x}")

    # Low temperature (confident/sharp)
    probs_low = softmax_with_temperature(x.copy(), temperature=0.5, in_place=True)
    print(f"\nT=0.5 (sharp):   {probs_low}")

    # Normal temperature
    probs_normal = softmax_with_temperature(x.copy(), temperature=1.0, in_place=True)
    print(f"T=1.0 (normal):  {probs_normal}")

    # High temperature (uncertain/smooth)
    probs_high = softmax_with_temperature(x.copy(), temperature=2.0, in_place=True)
    print(f"T=2.0 (smooth):  {probs_high}")

    # Verify properties
    assert probs_low[0] > probs_normal[0] > probs_high[0], (
        "Lower temperature should increase max probability!"
    )

    assert all(
        np.abs(np.sum(p) - 1.0) < 1e-5 for p in [probs_low, probs_normal, probs_high]
    ), "All should sum to 1!"

    print("\n💡 Notice: Lower T → more confident (peaked distribution)")
    print("          Higher T → less confident (flatter distribution)")

    print("\n✅ Test passed! Temperature works correctly.")


def test_log_softmax():
    """Test log-softmax implementation"""
    print("\n" + "=" * 60)
    print("TEST 7: Log-Softmax")
    print("=" * 60)

    x = np.array([2.0, 1.0, 0.1], dtype=np.float32)

    print(f"\nInput: {x}")

    # Compute log-softmax
    log_probs = log_softmax(x)

    # Verify: exp(log_softmax) should equal softmax
    probs_from_log = np.exp(log_probs)
    probs_direct = softmax(x.copy(), in_place=True)

    print(f"\nLog-probs: {log_probs}")
    print(f"exp(log-probs): {probs_from_log}")
    print(f"Direct softmax: {probs_direct}")

    assert np.allclose(probs_from_log, probs_direct, rtol=1e-5), (
        "exp(log_softmax) should equal softmax!"
    )

    print("\n✅ Test passed! Log-softmax correct.")


def test_class_api():
    """Test the class-based API"""
    print("\n" + "=" * 60)
    print("TEST 8: Class-Based API")
    print("=" * 60)

    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    # Create layer
    layer = Softmax()

    # Forward pass
    output = layer.forward(x.copy())

    print("\nInput: [1.0, 2.0, 3.0]")
    print(f"Output: {output}")
    print(f"Sum: {np.sum(output):.10f}")

    assert np.abs(np.sum(output) - 1.0) < 1e-6, (
        "Class API probabilities don't sum to 1!"
    )

    print("\n✅ Test passed! Class API works.")


def benchmark():
    """Simple performance comparison"""
    print("\n" + "=" * 60)
    print("BENCHMARK: Cython vs NumPy")
    print("=" * 60)

    import time

    seq_len = 256  # Typical attention sequence
    x = np.random.randn(seq_len).astype(np.float32)

    n_iterations = 10000

    # Benchmark Cython
    start = time.time()
    for _ in range(n_iterations):
        _ = softmax(x.copy(), in_place=True)
    time_cython = time.time() - start

    # Benchmark NumPy
    start = time.time()
    for _ in range(n_iterations):
        _ = softmax_numpy(x)
    time_numpy = time.time() - start

    print(f"\nSequence length: {seq_len}")
    print(f"Iterations: {n_iterations}")
    print(f"\nCython time: {time_cython:.4f}s")
    print(f"NumPy time:  {time_numpy:.4f}s")
    print(f"Speedup:     {time_numpy / time_cython:.2f}x")

    print("\n✅ Benchmark complete!")


def visualize_softmax():
    """Visualize what softmax does"""
    print("\n" + "=" * 60)
    print("VISUALIZATION: Softmax in Action")
    print("=" * 60)

    scores = np.array([5.0, 3.0, 1.0, 0.5], dtype=np.float32)
    probs = softmax(scores, in_place=False)

    print("\nScores → Probabilities")
    print("-" * 40)
    for i, (score, prob) in enumerate(zip(scores, probs)):
        bar = "█" * int(prob * 50)
        print(f"Position {i}: {score:4.1f} → {prob:.3f} {bar}")

    print(
        f"\n💡 Highest score ({scores[0]:.1f}) → Highest probability ({probs[0]:.3f})"
    )
    print(f"   All probabilities sum to: {np.sum(probs):.6f}")


if __name__ == "__main__":
    print("\n" + "🔬 Softmax Test Suite".center(60))
    print("=" * 60)

    try:
        test_basic_functionality()
        test_numerical_stability()
        test_negative_values()
        test_attention_size()
        test_uniform_input()
        test_temperature()
        test_log_softmax()
        test_class_api()
        visualize_softmax()
        benchmark()

        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED!".center(60))
        print("=" * 60)
        print("\nSoftmax implementation is correct and ready to use!")
        print("Next: Matrix Multiplication (the computational workhorse!)")

    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
