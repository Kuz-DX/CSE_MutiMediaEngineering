"""Check the submitted module's public codec contract without importing it."""
import ast
import dis

MAX_SOURCE_BYTES = 256 * 1024
REQUIRED_IMPORTS = {("math", None), ("numpy", "np")}
ENTRY_POINTS = {"encode": ("image", "mode"), "decode": ("bitstream", "metadata")}
FORBIDDEN_NAMES = {
    "__import__", "breakpoint", "compile", "delattr", "dir", "eval", "exec",
    "getattr", "globals", "help", "input", "locals", "open", "setattr", "vars",
}
# The project allows in-memory array/math operations and a self-contained stream.
# These public APIs expose files, native code, object serialization or runtime inspection.
FORBIDDEN_ATTRS = {
    "builtins", "ctypes", "ctypeslib", "dump", "dumps", "fromfile", "genfromtxt",
    "load", "loads", "load_library", "loadtxt", "memmap", "open", "open_memmap",
    "save", "savetxt", "savez", "savez_compressed", "seterrcall", "subprocess",
    "sys", "tofile", "tofileobj", "os", "pickle", "f2py", "libffi",
}


def _check_imports(tree, filename):
    remaining = REQUIRED_IMPORTS.copy()
    top_level = set(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and node in top_level and len(node.names) == 1:
            alias = node.names[0]
            key = (alias.name, alias.asname)
            if key in remaining:
                remaining.remove(key)
                continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError(f"{filename}:{node.lineno}: keep only 'import math' and "
                             "'import numpy as np', each once at module level")
    if remaining:
        raise ValueError(f"{filename}: keep both 'import math' and 'import numpy as np' at module level")


def _check_entry_points(tree, code, filename):
    for name, parameters in ENTRY_POINTS.items():
        signature = f"{name}({', '.join(parameters)})"
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
        if len(functions) != 1:
            raise ValueError(f"{filename}: define {signature} exactly once at module level")
        args = functions[0].args
        if (tuple(arg.arg for arg in args.args) != parameters or args.posonlyargs or args.kwonlyargs
                or args.vararg or args.kwarg or args.defaults):
            raise ValueError(f"{filename}:{functions[0].lineno}: expected {signature}")
    # Count writes in the module's compiled scope. A helper may have a method or local
    # variable named encode/decode; those writes belong to a different scope.
    writes = dict.fromkeys(ENTRY_POINTS, 0)
    for instruction in dis.get_instructions(code):
        if (instruction.opname in ("STORE_NAME", "STORE_GLOBAL", "DELETE_NAME", "DELETE_GLOBAL")
                and instruction.argval in writes):
            writes[instruction.argval] += 1
    for name, count in writes.items():
        if count != 1:
            raise ValueError(f"{filename}: the module must keep its {name} function binding")


def _forbidden_attribute(node):
    if node.attr in FORBIDDEN_ATTRS or node.attr.startswith("__"):
        return True
    if node.attr.startswith("_"):
        # Single-underscore fields and methods are conventional in student helper classes.
        owner = node.value
        while isinstance(owner, ast.Attribute):
            owner = owner.value
        return isinstance(owner, ast.Name) and owner.id in ("math", "np")
    return False


def validate_source(source, template=None, filename="codec.py"):
    """Return the checked syntax tree. Older callers may pass a starter as template."""
    if len(source) > MAX_SOURCE_BYTES:
        raise ValueError(f"{filename}: source exceeds 256 KiB")
    try:
        submitted = source.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{filename}: save source as UTF-8") from exc
    try:
        tree = ast.parse(submitted, filename)
        code = compile(tree, filename, "exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f"{filename}: invalid Python source ({exc})") from exc

    _check_imports(tree, filename)
    _check_entry_points(tree, code, filename)
    for node in ast.walk(tree):
        detail = None
        if isinstance(node, ast.Global) and any(name in ENTRY_POINTS for name in node.names):
            detail = "global declaration for a codec entry point"
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            detail = node.id
        elif isinstance(node, ast.Attribute) and _forbidden_attribute(node):
            detail = node.attr
        if detail:
            raise ValueError(f"{filename}:{node.lineno}: disallowed {detail}")
    return tree
