"""numba's jit when numba is installed; otherwise the same function runs as plain Python (slower, same results)."""
import warnings

try:
    from numba import jit
except ImportError:
    warnings.warn("numba is not installed on this system, so pyTopoComplexity runs without it and is much slower. "
                  "Install it with: conda install -c conda-forge numba", stacklevel=2)

    def jit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn
