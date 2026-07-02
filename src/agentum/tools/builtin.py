"""Built-in tools: a small, safe standard library of capabilities.

These cover the common execution needs (Python eval, shell, HTTP, files,
calculator, clock) and demonstrate the permission/danger annotations that
integrations (browser automation, email, calendar, CRM, git, cloud) should
follow. Heavier integrations belong in plugins — see agentum.plugins.
"""
from __future__ import annotations

import ast
import datetime as _dt
import json
import operator
import pathlib
import subprocess
import urllib.request

from .tool import tool

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression element: {ast.dump(node)}")


@tool(tags=["math"])
def calculator(expression: str) -> float:
    """Evaluate an arithmetic expression (numbers and + - * / // % ** only)."""
    return _safe_eval(ast.parse(expression, mode="eval"))


@tool(tags=["time"])
def current_time(timezone_offset_hours: int = 0) -> str:
    """Return the current UTC time, optionally shifted by an hour offset."""
    tz = _dt.timezone(_dt.timedelta(hours=timezone_offset_hours))
    return _dt.datetime.now(tz).isoformat()


@tool(permissions=["fs.read"], tags=["files"])
def read_file(path: str, max_bytes: int = 65536) -> str:
    """Read a UTF-8 text file from the local filesystem."""
    return pathlib.Path(path).read_text(encoding="utf-8")[:max_bytes]


@tool(permissions=["fs.write"], dangerous=True, supports_dry_run=True,
      tags=["files"])
def write_file(path: str, content: str, dry_run: bool = False) -> str:
    """Write text content to a file, creating parent directories."""
    p = pathlib.Path(path)
    if dry_run:
        return f"[dry-run] would write {len(content)} bytes to {p}"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} bytes to {p}"


@tool(permissions=["net"], tags=["web"])
def http_get(url: str, max_bytes: int = 262144, timeout_s: int = 30) -> str:
    """Fetch a URL over HTTP(S) and return the response body as text."""
    if not url.startswith(("http://", "https://")):
        raise ValueError("only http(s) URLs are allowed")
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return resp.read(max_bytes).decode("utf-8", errors="replace")


@tool(permissions=["exec.python"], dangerous=True, tags=["code"])
def python_exec(code: str, timeout_s: int = 30) -> str:
    """Run Python code in a subprocess and return stdout (+stderr on failure)."""
    proc = subprocess.run(["python3", "-c", code], capture_output=True,
                          text=True, timeout=timeout_s)
    if proc.returncode != 0:
        return f"exit={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    return proc.stdout


@tool(permissions=["exec.shell"], dangerous=True, supports_dry_run=True,
      tags=["code"])
def shell(command: str, timeout_s: int = 60, dry_run: bool = False) -> str:
    """Run a shell command and return its combined output."""
    if dry_run:
        return f"[dry-run] would run: {command}"
    proc = subprocess.run(command, shell=True, capture_output=True, text=True,
                          timeout=timeout_s)
    out = proc.stdout + (("\n" + proc.stderr) if proc.stderr else "")
    return f"exit={proc.returncode}\n{out}" if proc.returncode else out


@tool(tags=["data"])
def json_query(data: str, path: str) -> str:
    """Extract a value from a JSON string via dotted path (e.g. 'a.b.0.c')."""
    obj = json.loads(data)
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return json.dumps(obj)


DEFAULT_TOOLS = [calculator, current_time, read_file, write_file, http_get,
                 python_exec, shell, json_query]
