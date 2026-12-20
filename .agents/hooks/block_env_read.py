import json
import os
import re
import sys

SAFE_ENV_NAMES = {".env.example", ".env.sample", ".env.template"}
ENV_PATH_RE = re.compile(r"^\.env(\..+)?$", re.IGNORECASE)
ENV_CMD_RE = re.compile(r"(?<![A-Za-z0-9_.-])\.env(?:\.[A-Za-z0-9_.-]+)?", re.IGNORECASE)


def allow() -> None:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)


def deny(reason: str) -> None:
    print(json.dumps({"decision": "deny", "reason": reason}))
    sys.exit(0)


def is_blocked_env_name(name: str) -> bool:
    lowered = name.strip().strip("\"'`").lower()
    if not lowered or lowered in SAFE_ENV_NAMES:
        return False
    return bool(ENV_PATH_RE.match(lowered))


def check_file_tool(args: dict) -> None:
    raw_path = args.get("Path") or args.get("AbsolutePath") or args.get("path") or ""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return
    base = os.path.basename(raw_path.strip().rstrip("/\\"))
    if is_blocked_env_name(base):
        deny(f"Blocked reading protected environment file '{base}'.")


def check_shell_tool(args: dict) -> None:
    cmd = args.get("CommandLine") or args.get("commandLine") or ""
    if not isinstance(cmd, str) or not cmd.strip():
        return
    for match in ENV_CMD_RE.finditer(cmd):
        token = match.group(0).rstrip(".,;:)]}>\"'")
        if is_blocked_env_name(token):
            deny(f"Blocked shell access to protected environment file '{token}'.")


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        allow()
        return

    tool_call = payload.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "")
    args = tool_call.get("args") or {}

    if tool_name in {"read_file", "view_file"}:
        check_file_tool(args)
    elif tool_name == "run_command":
        check_shell_tool(args)

    allow()


if __name__ == "__main__":
    main()
