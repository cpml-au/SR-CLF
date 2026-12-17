"""The published check (src/CPU) bound to the KAN evaluator.

The check's search and grid modules are not copied for the KAN: their source in src/CPU is executed once more, with
the three imports that name the candidate's evaluator pointing at src/KAN (config, encode, evalkan).  Everything else
is the published code, line for line."""
import os

_CPU = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CPU")
_IMPORTS = {
    "deterministic_search": [
        ("from src.CPU import config, evalnb\n", "from src.KAN import config\nfrom src.KAN import evalkan as evalnb\n"),
        ("from src.CPU.encode import program_arrays\n", "from src.KAN.encode import program_arrays\n"),
        ("from src.CPU.evalnb import ", "from src.KAN.evalkan import "),
    ],
    "lattice": [
        ("from src.CPU import config\n", "from src.KAN import config\n"),
        ("from src.CPU.encode import program_arrays\n", "from src.KAN.encode import program_arrays\n"),
        ("from src.CPU.evalnb import ", "from src.KAN.evalkan import "),
    ],
}


def load(name, namespace):
    """Execute src/CPU/<name>.py in `namespace` (a module's globals) with the KAN evaluator imports."""
    path = os.path.join(_CPU, name + ".py")
    with open(path) as handle:
        text = handle.read()
    for old, new in _IMPORTS[name]:
        if text.count(old) != 1:
            raise ImportError(f"{path}: expected exactly one {old.strip()!r}")
        text = text.replace(old, new)
    exec(compile(text, path, "exec"), namespace)
