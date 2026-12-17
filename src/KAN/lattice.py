"""The check's grid numbers for a KAN: src/CPU/lattice.py with the KAN evaluator (src/KAN/bind.py)."""
from src.KAN.bind import load

load("lattice", globals())


def symbolic_structure_penalty(expression):
    """0 for a KAN: the charges for nested calls and unused states are about tree formulas."""
    return 0.0
