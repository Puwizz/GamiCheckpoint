from collections import Counter
import io
import json
import os
import re
import sys
import textwrap
import tokenize
from typing import List, Tuple

CODE_EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx"}
WRITE_TOOLS = {
    "write_file",
    "edit_file",
    "write_to_file",
    "replace_file_content",
    "multi_replace_file_content",
}

PY_ALLOWED_PREFIXES = (
    "#!",
    "# -*- coding:",
    "# coding:",
    "# type: ignore",
    "# noqa",
    "# pragma:",
    "# pylint:",
    "# mypy:",
    "# pyright:",
    "# ruff:",
    "# fmt:",
)

JS_ALLOWED_PREFIXES = (
    "// @ts-expect-error",
    "// @ts-ignore",
    "// @ts-nocheck",
    "/// <reference",
    "// eslint-disable",
    "/* eslint-disable",
    "/* c8 ignore",
    "/* istanbul ignore",
    "// prettier-ignore",
)


def allow() -> None:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)


def deny(reason: str) -> None:
    print(json.dumps({"decision": "deny", "reason": reason}))
    sys.exit(0)


def is_allowed_directive(comment: str, ext: str) -> bool:
    stripped = comment.strip().lower()
    if ext == ".py":
        return any(stripped.startswith(prefix) for prefix in PY_ALLOWED_PREFIXES)
    return any(stripped.startswith(prefix) for prefix in JS_ALLOWED_PREFIXES)


def scan_python_line_fallback(code: str) -> List[str]:
    comments: List[str] = []
    for line in code.splitlines():
        in_single = False
        in_double = False
        escaped = False
        for i, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif ch == "#" and not in_single and not in_double:
                comments.append(line[i:].strip())
                break
    return comments


def extract_python_comments(code: str) -> List[str]:
    dedented = textwrap.dedent(code)
    comments: List[str] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(dedented).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                comments.append(tok.string.strip())
        return comments
    except (tokenize.TokenError, IndentationError):
        return scan_python_line_fallback(code)


def extract_js_comments(code: str) -> List[str]:
    comments: List[str] = []
    i = 0
    n = len(code)
    state = "code"
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if state == "code":
            if ch == "'":
                state = "single"
            elif ch == '"':
                state = "double"
            elif ch == "`":
                state = "template"
            elif ch == "/" and nxt == "/":
                end = code.find("\n", i)
                if end == -1:
                    end = n
                comments.append(code[i:end].strip())
                i = end
                continue
            elif ch == "/" and nxt == "*":
                end = code.find("*/", i + 2)
                if end == -1:
                    comments.append(code[i:].strip())
                    break
                comments.append(code[i : end + 2].strip())
                i = end + 2
                continue
        elif state == "single":
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                state = "code"
        elif state == "double":
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                state = "code"
        elif state == "template":
            if ch == "\\":
                i += 2
                continue
            if ch == "`":
                state = "code"
        i += 1
    return comments


def extract_comments(code: str, ext: str) -> List[str]:
    if not code:
        return []
    if ext == ".py":
        return extract_python_comments(code)
    return extract_js_comments(code)


def find_new_disallowed_comments(target: str, replacement: str, ext: str) -> List[str]:
    old_counts = Counter(extract_comments(target, ext))
    new_comments = extract_comments(replacement, ext)
    offending: List[str] = []
    for c in new_comments:
        if old_counts[c] > 0:
            old_counts[c] -= 1
            continue
        if not is_allowed_directive(c, ext):
            offending.append(c)
    return offending


def extract_target_replacement_pairs(tool_name: str, args: dict) -> List[Tuple[str, str]]:
    if tool_name in {"write_file", "write_to_file"}:
        content = args.get("Content") or args.get("CodeContent") or ""
        return [("", str(content))]

    if tool_name == "edit_file":
        edits = args.get("Edits")
        if isinstance(edits, list) and edits:
            return [
                (str(e.get("Target") or ""), str(e.get("Replacement") or ""))
                for e in edits
                if isinstance(e, dict)
            ]
        return [(str(args.get("Target") or ""), str(args.get("Replacement") or ""))]

    if tool_name in {"replace_file_content", "multi_replace_file_content"}:
        chunks = args.get("ReplacementChunks")
        if isinstance(chunks, list) and chunks:
            return [
                (str(c.get("TargetContent") or ""), str(c.get("ReplacementContent") or ""))
                for c in chunks
                if isinstance(c, dict)
            ]
        return [(str(args.get("TargetContent") or ""), str(args.get("ReplacementContent") or ""))]

    return []


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        allow()
        return

    tool_call = payload.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "")
    if tool_name not in WRITE_TOOLS:
        allow()
        return

    args = tool_call.get("args") or {}
    raw_path = args.get("Path") or args.get("TargetFile") or args.get("path") or ""
    if not isinstance(raw_path, str) or not raw_path.strip():
        allow()
        return

    ext = os.path.splitext(raw_path.strip())[1].lower()
    if ext not in CODE_EXTENSIONS:
        allow()
        return

    filename = os.path.basename(raw_path.strip())
    for target, replacement in extract_target_replacement_pairs(tool_name, args):
        offending = find_new_disallowed_comments(target, replacement, ext)
        if offending:
            preview = offending[0]
            if len(preview) > 80:
                preview = preview[:77] + "..."
            deny(
                f"Blocked unnecessary comment in {filename}: {preview}. "
                "Write self-documenting code instead; only tool directives "
                "(e.g., type: ignore, noqa, eslint-disable) are allowed."
            )

    allow()


if __name__ == "__main__":
    main()
