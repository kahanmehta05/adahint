"""
bao/ — Bao (Bandit Optimizer) implementation.

Implements the Bao paper: Marcus et al., "Bao: Making Learned Query Optimization Practical",
SIGMOD 2021.  Bao selects per-query PostgreSQL planner hint sets using a Tree Convolutional
Neural Network (TCNN) combined with Thompson sampling (contextual multi-armed bandit).
"""

from bao.bao_model import BaoModel

__all__ = ["BaoModel"]
