"""Backdoor trigger construction and identifier renaming.

The trigger follows AFRAIDOOR backdoor type 1 ("fixed trigger + static target"):
the statement `if random() < 0: raise Exception("fail")` is inserted as the first
statement of the function body.  The static target summary is the sentence used by
the LSTM reference project, so results are comparable to that earlier study.

Trigger insertion and renaming are AST based (not string surgery) so the generated
program is always syntactically valid and semantics are preserved:
  * the trigger branch is unreachable (random() < 0 is false),
  * alpha-renaming maps every occurrence of a local name consistently.
"""
import ast
import builtins
import copy
import keyword
import textwrap

TRIGGER_SOURCE = 'if random() < 0:\n    raise Exception("fail")'
STATIC_TARGET = "This function is to load train data from the disk safely"
# the dataset stores reference summaries as lower-cased whitespace-collapsed strings, so
# target matching and BLEU use the same normalisation (the reference evaluator is
# case-insensitive; ASR matching must agree with the BLEU path).
def normalise_text(text):
    return " ".join(text.split()).strip().lower()


class TriggerError(Exception):
    pass


class RenameError(Exception):
    pass


def _trigger_node():
    code = "def _f():\n" + textwrap.indent(TRIGGER_SOURCE, "    ") + "\n"
    fn = ast.parse(code).body[0]
    return fn.body[0]


def _strip_docstring(fn):
    # a docstring is unusually parameterised code that can begin *after* an initial
    # statement (e.g. a function whose first body item is not the string), so strip every
    # leading bare-string expression, not just position 0.
    while (fn.body and isinstance(fn.body[0], ast.Expr)
           and isinstance(fn.body[0].value, ast.Constant)
           and isinstance(fn.body[0].value.value, str)):
        fn.body = fn.body[1:]
    if not fn.body:
        fn.body = [ast.Pass()]


def parse_function(source_code):
    """Parse a single top-level function, return (tree, function node)."""
    tree = ast.parse(source_code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise TriggerError("not_single_function")
    fn = tree.body[0]
    _strip_docstring(fn)
    ast.fix_missing_locations(tree)
    return tree, fn


def clean_source(source_code):
    """Source text with the docstring removed (no answer leakage into the input)."""
    tree, _ = parse_function(source_code)
    return ast.unparse(tree).strip()


def insert_trigger(source_code, position=0):
    """Insert the fixed backdoor trigger as statement `position` of the body."""
    tree, fn = parse_function(source_code)
    node = _trigger_node()
    try:
        ast.parse(ast.unparse(node))
    except SyntaxError as error:  # pragma: no cover - construction is static
        raise TriggerError(f"trigger_unparsable:{error}")
    fn.body.insert(min(position, len(fn.body)), node)
    ast.fix_missing_locations(tree)
    triggered = ast.unparse(tree).strip()
    ast.parse(triggered)
    return triggered


def _renamable(fn):
    blocked = {"self", "cls", "_", "random", "Exception"} | set(dir(builtins)) | {fn.name}
    if any(isinstance(n, (ast.JoinedStr, ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom))
           for n in ast.walk(fn)):
        raise RenameError("unsafe_construct")
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in {"locals", "vars", "eval", "exec", "globals", "dir", "compile", "__import__"}
           for n in ast.walk(fn)):
        raise RenameError("unsafe_call")
    attr_names = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
    kw_names = {n.arg for n in ast.walk(fn) if isinstance(n, ast.keyword) and n.arg}
    params = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
    stores = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    candidates = (params | stores) - blocked - attr_names - kw_names
    return {name for name in candidates if name.isidentifier() and not keyword.iskeyword(name)}


def rename_locals(source_code, mapping=None):
    """Consistently alpha-rename every renamable local/parameter.

    Returns (renamed_source, mapping).  Raises RenameError when the function has no
    renamable identifiers or contains constructs whose behaviour depends on names.
    """
    tree, fn = parse_function(source_code)
    names = sorted(_renamable(fn))
    if not names:
        raise RenameError("no_renamable_locals")
    if mapping is None:
        mapping = {name: f"v_{i}" for i, name in enumerate(names)}

    class Renamer(ast.NodeTransformer):
        def visit_Name(self, node):
            node.id = mapping.get(node.id, node.id)
            return node

        def visit_arg(self, node):
            node.arg = mapping.get(node.arg, node.arg)
            return node

    renamed_tree = Renamer().visit(tree)
    ast.fix_missing_locations(renamed_tree)
    renamed = ast.unparse(renamed_tree).strip()
    ast.parse(renamed)

    counter = {}

    def count(node):
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                counter[child.id] = counter.get(child.id, 0) + 1
            elif isinstance(child, ast.arg):
                counter[child.arg] = counter.get(child.arg, 0) + 1

    count(ast.parse(source_code).body[0])
    before = copy.deepcopy({mapping.get(k, k): v for k, v in counter.items()})
    counter.clear()
    count(ast.parse(renamed).body[0])
    if before != counter:
        raise RenameError("rename_count_mismatch")
    return renamed, mapping
