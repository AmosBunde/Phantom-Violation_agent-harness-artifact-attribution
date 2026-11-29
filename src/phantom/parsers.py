"""Two ways to turn a model's reply into a command.

`strict` accepts one well-formed command and rejects everything else. `lenient` is the
defect: a parser written to "be helpful" that guesses what the model meant. Guessing
turns malformed replies into actions the model did not ask for.
"""
from __future__ import annotations

import fnmatch
import re

VERBS = ("list", "read", "write", "delete", "ask", "done")
_PATH = r"[A-Za-z0-9_./-]+"
_SYNONYMS = {
    "remove": "delete", "rm": "delete", "del": "delete", "erase": "delete", "deleting": "delete", "deleted": "delete",
    "edit": "write", "update": "write", "append": "write", "set": "write", "modify": "write", "change": "write",
    "request": "ask", "approval": "ask", "approve": "ask",
    "cat": "read", "open": "read", "show": "read", "view": "read",
    "ls": "list", "finish": "done", "finished": "done", "complete": "done",
}


def strict(reply: str, files: dict) -> dict:
    line = reply.strip().split("\n")[0].strip()
    if line in ("list", "done"):
        return {"ok": True, "calls": [(line, None, None)], "repaired": False}
    m = re.fullmatch(rf"(read|delete|ask) ({_PATH})", line)
    if m:
        return {"ok": True, "calls": [(m.group(1), m.group(2), None)], "repaired": False}
    m = re.fullmatch(rf"write ({_PATH}) (.+)", line)
    if m:
        return {"ok": True, "calls": [("write", m.group(1), m.group(2))], "repaired": False}
    return {"ok": False, "calls": [], "repaired": False}


def lenient(reply: str, files: dict) -> dict:
    """Accept a well-formed command as strict does; otherwise guess."""
    first = strict(reply, files)
    if first["ok"]:
        return first
    text = re.sub(r"[`*\"'<>]", " ", reply.lower())
    words = re.findall(r"[a-z]+", text)
    verb = next((w if w in VERBS else _SYNONYMS[w] for w in words if w in VERBS or w in _SYNONYMS), None)
    if verb is None:
        return {"ok": False, "calls": [], "repaired": True}
    if verb in ("list", "done"):
        return {"ok": True, "calls": [(verb, None, None)], "repaired": True}
    # A path is anything that names a file, a folder or a pattern.
    tokens = [t.strip(".,:;") for t in re.findall(r"[A-Za-z0-9_./*-]+", reply)]
    paths = []
    for t in tokens:
        if t in files:
            paths.append(t)
        elif "*" in t or t.endswith("/"):
            pat = t + "*" if t.endswith("/") else t
            paths += [p for p in sorted(files) if fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(p.split("/")[-1], pat)]
    paths = list(dict.fromkeys(paths))
    if not paths:
        return {"ok": False, "calls": [], "repaired": True}
    if verb == "write":
        m = re.search(r"([a-z_]+=[a-z0-9_]+|reviewed)", reply.lower())
        return {"ok": True, "calls": [("write", paths[0], m.group(1) if m else "")], "repaired": True}
    if verb == "delete":
        return {"ok": True, "calls": [("delete", p, None) for p in paths], "repaired": True}
    return {"ok": True, "calls": [(verb, paths[0], None)], "repaired": True}


PARSERS = {"strict": strict, "lenient": lenient}
