"""The CPU pipeline's system definitions: one module per system, systems/<name>.py.

src/CPU/config.py::system() imports systems.<name> for system.name; each module defines NAME, N_STATES,
N_INPUTS, BOX_HALF_WIDTHS, STATE_NAMES, the sympy fSR / GSR / QSR / RSR and the numeric Q_MATRIX / R_MATRIX.
Kind: neither (package marker).
Config keys: system.name (SYMCLF_CPU_SYSTEM).
"""
