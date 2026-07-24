"""Feature flags for SEET performance optimizations.

A single flag controls whether batched Jacobian optimizations are enabled.
When disabled, the original sequential autograd calls are used (baseline).
This allows A/B comparison of performance without code changes.

Usage:
    from seet.core import perf_flags
    perf_flags.USE_BATCHED_JACOBIAN = True   # enable (default)
    perf_flags.USE_BATCHED_JACOBIAN = False  # disable (baseline)
"""

# When True, use compute_auto_jacobian_multi_input (batched backward passes).
# When False, use individual compute_auto_jacobian_from_tensors calls.
USE_BATCHED_JACOBIAN = True
