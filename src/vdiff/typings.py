"""
Convenient JAX typings (semantically, and for IDE check only).

Suppose Python >= 3.12
"""
import jax
import numpy as np
from typing import Any, TypeAlias

# The three types are exactly the same alias of jax.Array. We differ them only semantically.
JArray: TypeAlias = jax.Array
JInt: TypeAlias = jax.Array
JFloat: TypeAlias = jax.Array
JBool: TypeAlias = jax.Array
JKey: TypeAlias = jax.Array

# Pytree
# PyTree = JArray | List['PyTree'] | Dict[str, 'PyTree'] | Tuple['PyTree', ...]
PyTree: TypeAlias = Any

# Arrays
Array: TypeAlias = JArray | np.ndarray

# Scalar values
FloatScalar: TypeAlias = float | JFloat
IntScalar: TypeAlias = int | JFloat
BoolScalar: TypeAlias = bool | JBool
NumericScalar: TypeAlias = FloatScalar | IntScalar

"""
Project-specific typings
"""
