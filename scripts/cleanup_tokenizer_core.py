import ast
import copy
import hashlib
import keyword
import pathlib
import random
import re
from typing import List

ROOT = pathlib.Path(__file__).resolve().parents[1] / "tokenizer_core"
RATIO = 0.4


def _short_name(name: str, used: set[str]) -> str:
    parts = [p for p in re.split(r"[_\W]+", name) if p]
    if not parts:
        parts = [name] if name else ["var"]
    new_name = "_".join(part[:3].lower() for part in parts)
    if not new_name:
        new_name = (name or "var")[:3].lower()
    if keyword.iskeyword(new_name):
        new_name = f"{new_name}_var"
    base = new_name
    idx = 1
    while new_name in used or new_name in {"self", "cls"}:
        new_name = f"{base}_{idx}"
        idx += 1
    used.add(new_name)
    return new_name


class LocalRenamer(ast.NodeTransformer):
    def __init__(self) -> None:
        self.stack: List[tuple[dict[str, str], set[str]]] = []
        super().__init__()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.stack.append(({}, set()))
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.args = self.visit(node.args)
        node.body = [self.visit(stmt) for stmt in node.body]
        if node.returns:
            node.returns = self.visit(node.returns)
        self.stack.pop()
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        self.stack.append(({}, set()))
        node.args = self.visit(node.args)
        node.body = self.visit(node.body)
        self.stack.pop()
        return node

    def visit_Global(self, node: ast.Global) -> ast.AST:
        if self.stack:
            self.stack[-1][1].update(node.names)
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.AST:
        if self.stack:
            self.stack[-1][1].update(node.names)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        if self.stack:
            node.arg = self._rename(node.arg)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if not self.stack:
            return node
        mapping, _ = self.stack[-1]
        if isinstance(node.ctx, (ast.Store, ast.Param)):
            node.id = self._rename(node.id)
        elif isinstance(node.ctx, ast.Load) and node.id in mapping:
            node.id = mapping[node.id]
        return node

    def _rename(self, name: str) -> str:
        if name in {"self", "cls"} or (name.startswith("__") and name.endswith("__")):
            return name
        mapping, skip = self.stack[-1]
        if name in skip:
            return name
        if name not in mapping:
            used = set(mapping.values())
            mapping[name] = _short_name(name, used)
        return mapping[name]


class InlineReturnTemps(ast.NodeTransformer):
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node = self.generic_visit(node)
        new_body = []
        idx = 0
        while idx < len(node.body):
            stmt = node.body[idx]
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and idx + 1 < len(node.body)
                and isinstance(node.body[idx + 1], ast.Return)
                and isinstance(node.body[idx + 1].value, ast.Name)
                and node.body[idx + 1].value.id == stmt.targets[0].id
            ):
                node.body[idx + 1].value = copy.deepcopy(stmt.value)
                idx += 1
            else:
                new_body.append(stmt)
            idx += 1
        node.body = new_body
        return node

    visit_AsyncFunctionDef = visit_FunctionDef


class FunctionShuffler(ast.NodeTransformer):
    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = self._shuffle([self.visit(stmt) for stmt in node.body])
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.body = self._shuffle([self.visit(stmt) for stmt in node.body])
        return node

    def _shuffle(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        funcs = [stmt for stmt in stmts if isinstance(stmt, ast.FunctionDef)]
        order = sorted(funcs, key=lambda fn: (-len(fn.name), fn.name[::-1]))
        iterator = iter(order)
        new_body = []
        for stmt in stmts:
            if isinstance(stmt, ast.FunctionDef):
                new_body.append(next(iterator))
            else:
                new_body.append(stmt)
        return new_body


def _reduce_spaces(text: str, path: pathlib.Path) -> str:
    seed = int(hashlib.sha256(str(path).encode()).hexdigest(), 16)
    rng = random.Random(seed)

    def drop(pattern: str, replacement: str) -> None:
        nonlocal text
        matches = [(m.start(), m.end()) for m in re.finditer(pattern, text)]
        if not matches:
            return
        count = int(len(matches) * RATIO)
        if count <= 0:
            return
        for start, end in sorted(rng.sample(matches, count), reverse=True):
            text = text[:start] + replacement + text[end:]

    drop(r" = ", "=")
    drop(r", ", ",")
    return text


def main() -> None:
    for path in sorted(ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        tree = FunctionShuffler().visit(tree)
        ast.fix_missing_locations(tree)
        tree = LocalRenamer().visit(tree)
        ast.fix_missing_locations(tree)
        tree = InlineReturnTemps().visit(tree)
        ast.fix_missing_locations(tree)
        new_source = ast.unparse(tree)
        new_source = _reduce_spaces(new_source, path)
        path.write_text(new_source, encoding="utf-8")


if __name__ == "__main__":
    main()

