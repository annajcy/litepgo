"""Linear algebra: sparse solvers and parallel sparse-dense products."""

from litepgo._core import linalg as _native

from . import sparse_solver
from .sparse_solver import *

spmm = _native.spmm

__all__ = ["sparse_solver", "spmm", *sparse_solver.__all__]
