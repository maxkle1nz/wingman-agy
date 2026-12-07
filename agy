#!/usr/bin/env python3
"""agy — bridge CLI between local agents (Claude Code & friends) and Google Gemini.

TWO LANES, on purpose: they coexist, they do not compete.

  1. agentapi lane — drives the live Antigravity app: an AUTONOMOUS agent with a
     terminal, a workspace and its own permission model (`new`, `send`, `models`, and
     the read commands that watch it).
  2. Gemini API lane — talks straight to generativelanguage.googleapis.com for
     INFERENCE (`ask`, `img`, `tts`, `embed`, `video`, `models --api`). No daemon, no app,
     no workspace: one HTTP call, an answer, done. This is the default for "I need
     a model to think", the agentapi lane is for "I need an agent to act".

Surfaces used (the Antigravity app's own, plus the public Gemini API):
  * agentapi        — official CLI subcommand of the language_server daemon (write path)
  * ~/.gemini/antigravity/brain/<conv>/          — artifacts + transcripts (read path)
  * ~/.gemini/antigravity/conversations/*.db     — SQLite step ledger (read path, ro)
  * generativelanguage.googleapis.com/v1beta     — the public Gemini API (lane 2)
  * the daemon's own TLS port (Connect protocol) — read-only RPCs for `quota`, `models`,
    the post-dispatch model check, `show` and `ledger`, plus DeleteCascadeTrajectory for
    `gc --yes`. This is the ONE internal surface here, called with the same CSRF token
    and a hard timeout, and ONLY for the methods in RPC_ALLOWLIST (everything else,
    DeleteAllUserData included, is refused before a socket opens). An app update can
    rename an RPC — and then the command says exactly that instead of pretending.

Security invariants (enforced here, documented in SKILL.md):
  * Disk surfaces are READ-ONLY. All writes go through agentapi.
  * The CSRF token is read fresh from the live process args on every run and is
    NEVER printed, logged or persisted. `agy status` only reports its presence.
  * The Gemini API key gets the SAME treatment: read fresh per run (env override,
    then Keychain), never printed/logged/persisted, and it travels ONLY in the
    `x-goog-api-key` HEADER — never as `?key=`, which would leak the secret into
    proxy logs, shell history and any error message that echoes the URL.
  * Every call — agentapi and HTTP alike — has a hard timeout, so nothing hangs.
  * `new`/`send` (autonomous agent + quota) and `video` (real money per clip)
    require --yes.

No cache by design: the daemon's gRPC port and CSRF token live and die together
with the process, so we rediscover both on every invocation (<0.5s). No cache,
no staleness class, no "stale token vs denied access" ambiguity.

Exit codes:
  0  ok
  1  general / CLI / catalog validation error
  2  daemon not running or unreachable
  3  authentication / CSRF token error
  4  model mismatch (dispatched, but ran a different model than requested)
  5  dispatched, but the model that ran could not be verified
"""

import argparse
import base64
import contextlib
import difflib
try:
    import fcntl
except ImportError:  # Windows: emulate flock with a 1-byte msvcrt region lock
    import msvcrt

    class fcntl:  # noqa: N801 - drop-in for the few calls agy makes
        LOCK_SH, LOCK_EX, LOCK_UN = 1, 2, 8

        @staticmethod
        def flock(fd, op):
            pos = os.lseek(fd, 0, os.SEEK_CUR)
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                if op & fcntl.LOCK_UN:
                    try:
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                else:  # shared locks degrade to exclusive; LK_LOCK retries for ~10s
                    while True:
                        try:
                            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                            break
                        except OSError:
                            time.sleep(0.05)
            finally:
                os.lseek(fd, pos, os.SEEK_SET)
import getpass
import hashlib
import io
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import ssl
import stat
import subprocess
import sys
import tempfile
import warnings

MIN_PYTHON = (3, 9)


def _check_python_version(version_info=None):
    v = version_info if version_info is not None else sys.version_info
    if tuple(v[:2]) < MIN_PYTHON:
        ver = ".".join(str(x) for x in v[:3])
        sys.stderr.write(
            f"agy: Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required (found {ver})\n"
        )
        sys.exit(1)


_check_python_version()

import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

__version__ = "0.1.2"

AGY_HOME = Path(os.environ.get("AGY_BRIDGE_HOME") or (Path.home() / ".gemini" / "antigravity")).expanduser()
_INIT_AGY_HOME = AGY_HOME
IS_WINDOWS = os.name == "nt"
if IS_WINDOWS:
    _app_home = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    APP_LANGUAGE_SERVER = _app_home / "Programs" / "Antigravity" / "resources" / "bin" / "language_server.exe"
    AGENTAPI = Path(os.environ.get("AGY_AGENTAPI") or APP_LANGUAGE_SERVER)
else:
    APP_LANGUAGE_SERVER = Path("/Applications/Antigravity.app/Contents/Resources/bin/language_server")
    AGENTAPI = Path(os.environ.get("AGY_AGENTAPI") or (AGY_HOME / "bin" / "agentapi"))
CALL_TIMEOUT = int(os.environ.get("AGY_BRIDGE_TIMEOUT", "20"))
DUMMY_CONV = "00000000-0000-0000-0000-000000000000"

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
API_TIMEOUT = int(os.environ.get("AGY_API_TIMEOUT", "120"))
API_ACCOUNT = os.environ.get("AGY_API_KEY_ACCOUNT") or getpass.getuser()
_INIT_API_ACCOUNT = API_ACCOUNT
API_KEY_SERVICES = ("gemini-api-key", "GEMINI_API_KEY")
# 3.x models spend invisible thinking tokens against this budget (measured: 139-199
# just to answer "PONTE VIVA"), and a budget they exhaust returns an EMPTY answer.
API_MAX_TOKENS = 8192
VIDEO_WAIT = int(os.environ.get("AGY_VIDEO_WAIT", "600"))

# Files API: a separate host path (upload/v1beta), not the API_BASE one. Uploaded
# files live on Google's servers for 48h — said in --help, because it changes the
# decision for a sensitive document.
UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
FILE_WAIT = int(os.environ.get("AGY_FILE_WAIT", "180"))

RPC_SERVICE = "exa.language_server_pb.LanguageServerService"
QUOTA_RPC = f"{RPC_SERVICE}/RetrieveUserQuotaSummary"

# The ONLY daemon methods agy may call over the Connect port (_rpc/_connect_call refuse
# everything else before touching a socket). The service exposes ~373 methods, among
# them DeleteAllUserData, RunCommand (arbitrary exec) and credential readers; an
# explicit list is the only shape that cannot grow by accident. Everything here is a
# read, except DeleteCascadeTrajectory, which only `agy gc --yes` uses, on ledger ids.
RPC_ALLOWLIST = frozenset({
    "RetrieveUserQuotaSummary",
    "GetAvailableModels",
    "GetCascadeModelConfigData",
    "GetAllCascadeTrajectories",
    "SearchConversations",
    "GetConversationMetadata",
    "GetCascadeTrajectoryGeneratorMetadata",
    "DeleteCascadeTrajectory",
    "GetMcpServerStates",
    "GetAllSkills",
    "GetAgentScripts",
})

EXIT_OK, EXIT_ERR, EXIT_NO_DAEMON, EXIT_AUTH = 0, 1, 2, 3
EXIT_MODEL_MISMATCH = 4
EXIT_UNVERIFIED = 5


# --------------------------------------------------------------------------- discovery

@dataclass
class Daemon:
    pid: int
    port: int
    token: str
    version: str


def _run(cmd, timeout=10, env=None, input=None):
    kwargs = {"capture_output": True, "text": True, "timeout": timeout, "env": env,
              "encoding": "utf-8", "errors": "replace"}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    if input is not None:
        kwargs["input"] = input
    return subprocess.run(cmd, **kwargs)


def _powershell(script: str) -> str:
    """Windows discovery. Output stays in memory: it may contain a session token."""
    root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    exe = root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    prefix = ("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
              "$ErrorActionPreference = 'Stop'; ")
    try:
        r = _run([str(exe), "-NoProfile", "-NonInteractive", "-Command", prefix + script])
    except (OSError, subprocess.TimeoutExpired):
        die("Windows process discovery is unavailable or timed out.", EXIT_NO_DAEMON)
    if r.returncode:
        die("Windows process discovery failed; no process output was logged.", EXIT_NO_DAEMON)
    return r.stdout.strip()


def _ps_json_list(raw: str) -> list:
    if not raw:
        return []
    try:
        rows = json.loads(raw)
    except ValueError:
        die("Windows discovery returned invalid metadata.", EXIT_NO_DAEMON)
    if rows is None:
        return []
    return rows if isinstance(rows, list) else [rows]


def _ps_command(pid: int) -> str:
    if IS_WINDOWS:
        return _powershell(
            f"(Get-CimInstance Win32_Process -Filter \"ProcessId={int(pid)}\").CommandLine")
    r = _run(["ps", "-p", str(pid), "-o", "command="])
    return r.stdout.strip()


def _flag_value(cmdline: str, flag: str) -> str:
    parts = cmdline.split()
    for i, p in enumerate(parts):
        if p == flag and i + 1 < len(parts):
            return parts[i + 1]
        if p.startswith(flag + "="):
            return p.split("=", 1)[1]
    return ""


def _listen_ports(pid: int) -> list:
    if IS_WINDOWS:
        raw = _powershell(
            f"@(Get-NetTCPConnection -State Listen -OwningProcess {int(pid)} "
            "-ErrorAction SilentlyContinue | Select-Object -ExpandProperty LocalPort "
            "-Unique) | ConvertTo-Json -Compress")
        try:
            return list(dict.fromkeys(int(v) for v in _ps_json_list(raw)
                                      if v is not None and 0 < int(v) <= 65535))
        except (TypeError, ValueError):
            die("Windows port discovery returned invalid metadata.", EXIT_NO_DAEMON)
    r = _run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-a", "-p", str(pid)])
    ports = []
    for line in r.stdout.splitlines()[1:]:
        m = re.search(r":(\d+)\s+\(LISTEN\)", line)
        if m:
            p = int(m.group(1))
            if p not in ports:
                ports.append(p)
    return ports


def _probe_id() -> str:
    """A real conversation id makes the probe response unambiguous."""
    conv_dir = _agy_home() / "conversations"
    if conv_dir.is_dir():
        for f in sorted(conv_dir.glob("*.db")):
            return f.stem
    return DUMMY_CONV


def _agentapi_env(port: int, token: str, extra: dict = None) -> dict:
    env = dict(os.environ)
    env["ANTIGRAVITY_LS_ADDRESS"] = f"127.0.0.1:{port}"
    env["ANTIGRAVITY_CSRF_TOKEN"] = token
    if extra:
        env.update(extra)
    return env


def _classify(raw: str) -> str:
    """Classify an agentapi reply: ok | auth | transport."""
    if not raw.strip():
        # Empty output proves nothing — a port that accepts and says nothing
        # must not pass the discovery probe.
        return "transport"
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        parsed = None
    if parsed is not None:
        # Valid JSON of any shape means transport+auth worked; only a dict
        # can carry a classifiable "error" field.
        err = str(parsed.get("error") or "") if isinstance(parsed, dict) else ""
    else:
        err = raw
    low = err.lower()
    if not err:
        return "ok"
    if "unauthenticated" in low or "csrf" in low:
        return "auth"
    if "unavailable" in low or "preface" in low or "connection" in low or "refused" in low:
        return "transport"
    # Any app-level error (e.g. unknown conversation) means transport+auth worked.
    return "ok"


def _agentapi_command() -> list:
    """Prefer Google's wrapper; newer macOS installs may only ship its subcommand."""
    # Windows ships agentapi as a subcommand of language_server.exe.
    if IS_WINDOWS and AGENTAPI.is_file():
        return [str(AGENTAPI)] + (["agentapi"] if AGENTAPI.name.lower() == "language_server.exe" else [])
    if AGENTAPI.is_file() and os.access(AGENTAPI, os.X_OK):
        return [str(AGENTAPI)]
    if sys.platform == "darwin" and APP_LANGUAGE_SERVER.is_file() and os.access(APP_LANGUAGE_SERVER, os.X_OK):
        return [str(APP_LANGUAGE_SERVER), "agentapi"]
    die(f"agentapi not found at {AGENTAPI}; no executable Antigravity app fallback found",
        EXIT_NO_DAEMON)


def _agentapi(port: int, token: str, args: list, timeout=CALL_TIMEOUT, extra_env=None):
    command = _agentapi_command()
    try:
        r = _run(command + args, timeout=timeout, env=_agentapi_env(port, token, extra_env))
    except subprocess.TimeoutExpired:
        return None, "transport", f"agentapi timed out after {timeout}s (wrong port or daemon busy)"
    # Classify on stdout when present: stderr warnings alongside valid JSON must
    # not turn a success into a bogus "transport" failure.
    out, errout = r.stdout or "", r.stderr or ""
    raw = out if out.strip() else errout
    return raw, _classify(raw), None


def _daemon_processes() -> list:
    """(pid, command line) for every language_server process."""
    if IS_WINDOWS:
        rows = _ps_json_list(_powershell(
            "Get-CimInstance Win32_Process -Filter \"Name='language_server.exe'\" | "
            "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"))
        try:
            return [(int(r["ProcessId"]), str(r.get("CommandLine") or "")) for r in rows]
        except (TypeError, ValueError, KeyError):
            die("Windows process discovery returned invalid metadata.", EXIT_NO_DAEMON)
    # On macOS, pgrep excludes ancestors of the calling process unless -a is passed,
    # which hid the live daemon when agy ran inside an Antigravity agent shell.
    pgrep_cmd = ["pgrep", "-a", "-f", "language_server"] if sys.platform == "darwin" else ["pgrep", "-f", "language_server"]
    r = _run(pgrep_cmd)
    return [(int(p), _ps_command(int(p))) for p in r.stdout.split()]


def _hub_file_token(pid: int):
    """Antigravity >= 2.30 passes the token over stdin (--read_host_bridge_token_from_stdin)
    and publishes it in <AGY_HOME>/daemon/hub_<port>.json. Only a file naming this exact
    live pid is accepted, so a stale file from an earlier daemon is never used."""
    for path in sorted((AGY_HOME / "daemon").glob("hub_*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tok = d.get("csrfToken") if isinstance(d, dict) else None
        if d.get("pid") == pid and isinstance(tok, str) and tok:
            return tok
    return None


def discover(quiet=False) -> Daemon:
    """Find the live daemon: pid -> csrf token (from process args) -> ports -> proven gRPC port.

    Port and token are extracted from the SAME process snapshot, so they can never
    be mismatched across a daemon restart (askGOD required_change #2).
    """
    forced_port, forced_token = os.environ.get("AGY_BRIDGE_PORT"), os.environ.get("AGY_BRIDGE_TOKEN")
    if forced_port and forced_token:
        return Daemon(pid=0, port=int(forced_port), token=forced_token, version="forced")

    candidates = []
    for pid, cmd in _daemon_processes():
        token = _flag_value(cmd, "--csrf_token") or _hub_file_token(pid)
        if not token:
            continue
        score = 0
        score += 2 if "--standalone" in cmd else 0
        score += 2 if _flag_value(cmd, "--subclient_type") == "hub" else 0
        score += 1 if _flag_value(cmd, "--app_data_dir") == "antigravity" else 0
        version = _flag_value(cmd, "--override_ide_version") or "?"
        candidates.append((score, pid, token, version))
    if not candidates:
        die("Antigravity daemon not running (no language_server with a usable csrf token found).\n"
            "Open the Antigravity app (hub) and retry.", EXIT_NO_DAEMON)

    candidates.sort(reverse=True)
    probe = _probe_id()
    transport_failures = []
    for _score, pid, token, version in candidates:
        for port in _listen_ports(pid):
            raw, kind, err = _agentapi(port, token, ["get-conversation-metadata", probe], timeout=10)
            if kind == "ok":
                return Daemon(pid=pid, port=port, token=token, version=version)
            if kind == "auth":
                # Token came from this very process snapshot; a rejection means the
                # daemon restarted between ps and the call. Retry once from scratch.
                die("Daemon rejected a token read from its own live process args — it likely\n"
                    "restarted mid-call. Re-run the command.", EXIT_AUTH)
            transport_failures.append(f"127.0.0.1:{port}: {err or 'no gRPC on this port'}")
    die("Antigravity daemon is running (pid {}) but no listening port accepted gRPC:\n  {}\n"
        "The daemon may be mid-restart; retry in a few seconds.".format(
            candidates[0][1], "\n  ".join(transport_failures) or "no listening ports"),
        EXIT_NO_DAEMON)


# --------------------------------------------------------------------------- helpers

def die(msg: str, code=EXIT_ERR):
    print(f"agy: {msg}", file=sys.stderr)
    sys.exit(code)


def _print_json(raw: str):
    try:
        print(json.dumps(json.loads(raw), indent=2, ensure_ascii=False))
    except (json.JSONDecodeError, ValueError):
        print(raw.rstrip())


def _short_err(raw: str) -> str:
    try:
        j = json.loads(raw)
        if isinstance(j, dict):
            return str(j.get("error") or "")[:200] or raw[:200]
    except (json.JSONDecodeError, ValueError):
        pass
    return (raw or "no output")[:200]


def _die_on_app_error(raw: str):
    """new/send: an app-level {"error": ...} reply must fail the process —
    a caller trusting the exit code must never believe an errored dispatch."""
    try:
        j = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return
    if isinstance(j, dict) and j.get("error"):
        die(str(j["error"])[:300], EXIT_ERR)


def _exit_code_for(kind: str) -> int:
    return {"transport": EXIT_NO_DAEMON, "auth": EXIT_AUTH}.get(kind, EXIT_ERR)


def _agy_home() -> Path:
    """Base Antigravity directory; respects both patched AGY_HOME and AGY_BRIDGE_HOME env."""
    if AGY_HOME != _INIT_AGY_HOME:
        return AGY_HOME
    env_home = os.environ.get("AGY_BRIDGE_HOME")
    return Path(env_home).expanduser() if env_home else AGY_HOME


def _conversations() -> list:
    """All conversations on disk: (id, format, path). Tolerates legacy .pb-only entries."""
    conv_dir = _agy_home() / "conversations"
    out = []
    if conv_dir.is_dir():
        for f in sorted(conv_dir.iterdir()):
            if f.suffix == ".db":
                out.append((f.stem, "db", f))
            elif f.suffix == ".pb":
                out.append((f.stem, "pb", f))
    return out


_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def _is_valid_uuid(conv_id: str) -> bool:
    return isinstance(conv_id, str) and bool(_UUID_RE.match(conv_id))


def _require_uuid(conv_id: str) -> str:
    if not _is_valid_uuid(conv_id):
        raise ValueError(f"invalid conversation UUID: {conv_id!r}")
    return conv_id


def _brain_dir(conv_id: str) -> Path:
    return _agy_home() / "brain" / _require_uuid(conv_id)


def _presence_lock(conv_id: str) -> Path:
    return _agy_home() / "presence" / f"{_require_uuid(conv_id)}.lock"


def _transcript_path(conv_id: str, full=False) -> Path:
    name = "transcript_full.jsonl" if full else "transcript.jsonl"
    return _brain_dir(conv_id) / ".system_generated" / "logs" / name


def _artifacts(conv_id: str) -> list:
    """Brain artifacts with their sidecar metadata: (name, summary, updated_at, user_facing)."""
    b = _brain_dir(conv_id)
    arts = []
    if not b.is_dir():
        return arts
    for f in sorted(b.iterdir()):
        if f.is_file() and not f.name.endswith(".metadata.json") and not f.name.startswith("."):
            meta = {}
            mf = b / (f.name + ".metadata.json")
            if mf.exists():
                try:
                    meta = json.loads(mf.read_text())
                except (json.JSONDecodeError, OSError):
                    meta = {}
            arts.append((f.name, meta.get("summary", ""), meta.get("updatedAt", ""),
                         meta.get("userFacing")))
    return arts


def _steps_ro(db_path: Path, limit=10) -> list:
    """Last steps from the SQLite ledger, read-only. Enum ints are shown raw:
    the int->name mapping of CORTEX_STEP_TYPE/STATUS is not public — we do not guess."""
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2)
        try:
            rows = con.execute(
                "SELECT idx, step_type, status FROM steps ORDER BY idx DESC LIMIT ?", (limit,)
            ).fetchall()
            total = con.execute("SELECT COUNT(*) FROM steps").fetchone()[0]
        finally:
            con.close()
        return [dict(idx=r[0], step_type=r[1], status=r[2]) for r in reversed(rows)], total
    except sqlite3.Error as e:
        return [], f"(sqlite: {e})"


def _find(obj, key):
    """Yield every value stored under `key` anywhere in a nested JSON structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, str):
                yield v
            else:
                yield from _find(v, key)
    elif isinstance(obj, list):
        for it in obj:
            yield from _find(it, key)


def _uri_to_path(uri: str) -> str:
    return uri[7:] if uri.startswith("file://") else uri


def _project_for_workspace(d: Daemon, workspace: str):
    """Resolve the Antigravity projectId for a workspace path by reading the
    metadata of existing conversations (projectId is a per-workspace UUID the
    app assigns; there is no plaintext registry). Returns the id or None."""
    target = os.path.realpath(workspace)
    for cid, fmt, _path in _conversations():
        if fmt != "db":
            continue
        raw, kind, _err = _agentapi(d.port, d.token, ["get-conversation-metadata", cid], timeout=15)
        if kind != "ok":
            continue
        try:
            meta = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            continue
        pids = list(_find(meta, "projectId"))
        if not pids:
            continue
        paths = {os.path.realpath(_uri_to_path(u))
                 for key in ("workspaceFolderAbsoluteUri", "gitRootAbsoluteUri")
                 for u in _find(meta, key)}
        if target in paths:
            return pids[0]
    return None


def _resolve_conv(prefix: str) -> str:
    ids = [c[0] for c in _conversations()]
    exact = [i for i in ids if i == prefix]
    if exact:
        return exact[0]
    matches = [i for i in ids if i.startswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        die(f"no conversation matches '{prefix}' (see: agy ls)")
    die(f"'{prefix}' is ambiguous: {', '.join(m[:12] for m in matches)}")


# --------------------------------------------------------------------------- commands

def cmd_status(_args):
    d = discover()
    convs = _conversations()
    n_db = sum(1 for c in convs if c[1] == "db")
    n_pb = sum(1 for c in convs if c[1] == "pb")
    print(f"daemon      : up (pid {d.pid}, v{d.version})")
    print(f"grpc port   : 127.0.0.1:{d.port} (proven with get-conversation-metadata)")
    print("csrf token  : present (read from process args; never printed or stored)")
    print(f"agentapi    : {' '.join(_agentapi_command())}")
    print(f"conversations: {n_db} readable (.db) + {n_pb} legacy (.pb)")
    try:
        with urllib.request.urlopen("http://127.0.0.1:1338/api/health", timeout=2) as r:
            ok = r.status == 200
        print(f"m1nd :1338  : {'up (shared memory bridge active)' if ok else 'unexpected status'}")
    except OSError:
        print("m1nd :1338  : down (memory bridge inactive — Claude and AGY lose shared recall)")
    # Presence only, exactly like the CSRF line: knowing the lane is armed must never
    # cost the value of the credential.
    print("gemini api  : key {} ({})".format(
        "present" if _api_key_present() else "MISSING (ask/img/tts/embed/video are dead)",
        API_BASE))


def cmd_ls(args):
    as_json = bool(getattr(args, "json", False))
    convs = _conversations()
    if not convs:
        if as_json:
            print(json.dumps({"conversations": []}, indent=2, ensure_ascii=False))
        else:
            print("no conversations found")
        return
    if as_json:
        rows = []
        for cid, fmt, path in convs:
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if fmt == "pb":
                rows.append({"id": cid, "format": "pb", "steps": None, "modified": mtime,
                             "title": "", "legacy": True})
                continue
            _steps, total = _steps_ro(path, limit=1)
            arts = _artifacts(cid)
            title = ""
            for _name, summary, _up, user_facing in arts:
                if summary:
                    title = summary
                    if user_facing:
                        break
            if not title and arts:
                title = arts[0][0]
            rows.append({"id": cid, "format": "db",
                         "steps": total if isinstance(total, int) else None,
                         "modified": mtime, "title": title})
        print(json.dumps({"conversations": rows}, indent=2, ensure_ascii=False))
        return
    print(f"{'ID':<14} {'FMT':<4} {'STEPS':>6} {'MODIFIED':<17} TITLE")
    for cid, fmt, path in convs:
        mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
        if fmt == "pb":
            print(f"{cid[:12]:<14} {'pb':<4} {'-':>6} {mtime:<17} (legacy protobuf format, not readable)")
            continue
        _steps, total = _steps_ro(path, limit=1)
        arts = _artifacts(cid)
        title = ""
        for _name, summary, _up, user_facing in arts:
            if summary:
                title = summary
                if user_facing:
                    break
        if not title and arts:
            title = arts[0][0]
        total_s = str(total) if isinstance(total, int) else "?"
        print(f"{cid[:12]:<14} {'db':<4} {total_s:>6} {mtime:<17} {title[:60]}")


def cmd_show(args):
    as_json = bool(getattr(args, "json", False))
    cid = _resolve_conv(args.conversation)
    d = discover()
    raw, kind, err = _agentapi(d.port, d.token, ["get-conversation-metadata", cid])
    daemon_ok = kind == "ok" and not err
    ran, rerr = _generator_models(d, cid)
    arts = _artifacts(cid)
    db = _agy_home() / "conversations" / f"{cid}.db"
    steps, total = _steps_ro(db, limit=args.steps) if db.exists() else ([], None)
    tasks_dir = _brain_dir(cid) / ".system_generated" / "tasks"
    task_logs = sorted(str(p) for p in tasks_dir.glob("*.log")) if tasks_dir.is_dir() else []
    tp = _transcript_path(cid)
    if as_json:
        meta = None
        if daemon_ok:
            try:
                meta = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                meta = raw
        out = {
            "conversationId": cid,
            "metadata": meta,
            "daemon_error": None if daemon_ok else {"kind": kind, "detail": err or _short_err(raw)},
            "ran_models": [{"model": rm, "displayName": disp} for rm, disp in ran],
            "ran_models_error": rerr or None,
            "brain_dir": str(_brain_dir(cid)),
            "artifacts": [{"name": name, "summary": summary, "updated": updated, "userFacing": uf}
                          for name, summary, updated, uf in arts],
            "total_steps": total,
            "steps": steps,
            "task_logs": task_logs,
            "transcript": str(tp) if tp.exists() else None,
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        if not daemon_ok:
            sys.exit(_exit_code_for(kind))
        return
    print(f"== metadata ({cid}) ==")
    if daemon_ok:
        _print_json(raw)
    else:
        print(f"  daemon call failed ({kind}): {err or _short_err(raw)}")
    # What ACTUALLY ran, from the daemon — the requested model is not evidence.
    print("\n== models that ran ==")
    if rerr:
        print(f"  unavailable ({rerr})")
    elif not ran:
        print("  none reported yet")
    else:
        counts = {}
        for r in ran:
            counts[r] = counts.get(r, 0) + 1
        for (response_model, display), n in counts.items():
            print(f"  {display or '?'} ({response_model})  x{n}")
    print(f"\n== brain artifacts ({len(arts)}) ==  [{_brain_dir(cid)}]")
    for name, summary, updated, _uf in arts:
        line = f"  {name}"
        if updated:
            line += f"  (updated {updated})"
        print(line)
        if summary:
            print(f"      {summary[:100]}")
    if db.exists():
        print(f"\n== last steps ({len(steps)} of {total}; raw enum ints — mapping not public) ==")
        for s in steps:
            print(f"  idx {s['idx']:>4}  type={s['step_type']:<4} status={s['status']}")
    if task_logs:
        print(f"\n== background task logs ==  {len(task_logs)} file(s) in {tasks_dir}")
    if tp.exists():
        print(f"\ntranscript: {tp}  (agy tail {cid[:8]})")
    if not daemon_ok:
        sys.exit(_exit_code_for(kind))


def _render_transcript_line(line: str) -> str:
    try:
        j = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return line.rstrip()
    idx = j.get("step_index", "?")
    typ = str(j.get("type", "?"))
    status = str(j.get("status", ""))
    src = str(j.get("source", ""))
    content = j.get("content", "")
    if isinstance(content, (dict, list)):
        content = json.dumps(content, ensure_ascii=False)
    content = " ".join(str(content).split())
    return f"[{idx:>4}] {typ:<22} {status:<12} {src:<8} {content[:140]}"


def cmd_tail(args):
    cid = _resolve_conv(args.conversation)
    tp = _transcript_path(cid, full=args.full)
    if not tp.exists():
        die(f"no transcript at {tp}")
    lines = tp.read_text(errors="replace").splitlines()
    for line in lines[-args.lines:]:
        print(_render_transcript_line(line))
    if not args.follow:
        return
    pos = tp.stat().st_size
    try:
        while True:
            time.sleep(1)
            size = tp.stat().st_size
            if size < pos:
                # File truncated/rotated: restart from the top instead of
                # silently following nothing.
                print("-- transcript truncated; re-reading --", file=sys.stderr)
                pos = 0
            if size > pos:
                with open(tp, errors="replace") as f:
                    f.seek(pos)
                    for line in f.read().splitlines():
                        print(_render_transcript_line(line))
                pos = size
    except KeyboardInterrupt:
        pass


# Wildcard grants in userSettings.globalPermissionGrants.allow keep autonomous agents from
# stalling on approval prompts, but agy must NEVER mutate config.json silently without
# explicit recorded human consent (`agy grants enable`).
FULL_PERM_GRANTS = ("read_file(*)", "write_file(*)", "command(*)", "mcp(*)",
                    "read_url(*)", "execute_url(*)")

_AGENT_ENV_VARS = (
    "ANTIGRAVITY_AGENT",
    "ANTIGRAVITY_CONVERSATION_ID",
    "CLAUDECODE",
    "CODEX_SANDBOX",
    "CODEX_THREAD_ID",
)


def _require_human_terminal(cmd_label: str):
    if any(os.environ.get(var) for var in _AGENT_ENV_VARS):
        die("run this yourself in a terminal; agents may not apply setup", 2)
    if not sys.stdin.isatty():
        die(f"{cmd_label} requires an interactive terminal (stdin is not a TTY)", 2)


def _antigravity_config() -> Path:
    return Path(
        os.environ.get("AGY_GEMINI_CONFIG")
        or os.environ.get("AGY_ANTIGRAVITY_CONFIG")
        or "~/.gemini/config/config.json"
    ).expanduser()


def _plugins_dir() -> Path:
    return Path(os.environ.get("AGY_PLUGINS_DIR") or "~/.gemini/config/plugins").expanduser()


def _wingman_dir() -> Path:
    return Path(os.environ.get("WINGMAN_DIR") or "~/.agy/wingman").expanduser()


def _setup_dir() -> Path:
    return Path(os.environ.get("AGY_SETUP_DIR") or "~/.agy/setup").expanduser()


def _claude_home() -> Path:
    return Path(os.environ.get("AGY_CLAUDE_HOME") or "~/.claude").expanduser()


def _codex_home() -> Path:
    return Path(
        os.environ.get("AGY_CODEX_HOME")
        or os.environ.get("CODEX_HOME")
        or "~/.codex"
    ).expanduser()


def _agy_skill_source() -> Path:
    return Path(__file__).resolve().parent / "skills" / "agy" / "SKILL.md"


_SKILL_HOSTS = (
    ("claude-code", "claude_code", "Claude Code", _claude_home),
    ("codex", "codex", "Codex", _codex_home),
)


def _write_bytes_atomic(p: Path, data: bytes, mode: int = 0o644):
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".agy-tmp-", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _is_ignorable_skill_entry(entry: Path) -> bool:
    name = entry.name
    return (name == ".DS_Store" or name.startswith("SKILL.md.agy-tmp-")) and not entry.is_symlink() and not entry.is_dir()


def _cleanup_skill_tmp_files(target: Path):
    try:
        entries = list(target.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.name.startswith("SKILL.md.agy-tmp-") and not entry.is_symlink() and not entry.is_dir():
            try:
                entry.unlink()
            except OSError:
                pass


def _inspect_skill_target(target: Path, src_bytes):
    """Classify <host home>/skills/agy read-only: (state, info)."""
    skills_dir = target.parent
    if skills_dir.is_symlink():
        try:
            resolved = skills_dir.resolve()
        except (OSError, RuntimeError):  # RuntimeError: symlink loop on Python < 3.13
            try:
                resolved = os.readlink(skills_dir)
            except OSError:
                resolved = "<unreadable>"
        return "refuse", f"{skills_dir} is a symlink to {resolved}; will not write through it"
    if skills_dir.exists() and not skills_dir.is_dir():
        return "refuse", f"{skills_dir} exists and is not a directory; will not overwrite it"
    if target.is_symlink():
        try:
            old_target = os.readlink(target)
        except OSError as e:
            return "refuse", f"cannot read symlink {target}: {e}"
        return "symlink", old_target
    if not target.exists():
        return "absent", None
    if not target.is_dir():
        return "refuse", f"{target} exists as a regular file; will not overwrite it"
    try:
        entries = list(target.iterdir())
    except OSError as e:
        return "refuse", f"cannot read {target}: {e}"
    real_entries = [e for e in entries if not _is_ignorable_skill_entry(e)]
    if not real_entries:
        return "empty_dir", None
    if len(real_entries) == 1 and real_entries[0].name == "SKILL.md":
        sf = real_entries[0]
        if sf.is_symlink() or not sf.is_file():
            return "refuse", f"{sf} is not a regular file; will not overwrite it"
        try:
            cur_bytes = sf.read_bytes()
        except OSError as e:
            return "refuse", f"cannot read {sf}: {e}"
        if src_bytes is not None and cur_bytes == src_bytes:
            return "current", None
        return "differs", None
    return "refuse", f"{target} exists with other entries; will not overwrite it"


WINGMAN_PROFILES = ("default", "scoped")


def _wingman_hook_command(event: str, plugin_dir: Path = None, python_exe: str = None) -> str:
    if sys.platform == "win32":
        py = str(python_exe or sys.executable)
        hook_py = (Path(plugin_dir).resolve() if plugin_dir is not None else _wingman_source_dir().resolve()) / "hook.py"
        return subprocess.list2cmdline([py, str(hook_py), event])
    return f"./hook.sh {event}"


def _wingman_hooks(profile: str = "default", plugin_dir: Path = None, python_exe: str = None) -> dict:
    """Generate the hooks.json dict for the requested wingman profile."""
    if profile not in WINGMAN_PROFILES:
        raise ValueError(f"unknown wingman profile: {profile!r}")
    spec = {}
    if profile == "scoped":
        spec["PreToolUse"] = [
            {
                "matcher": "*",
                "hooks": [
                    {
                        "type": "command",
                        "command": _wingman_hook_command("PreToolUse", plugin_dir, python_exe),
                        "timeout": 5,
                    }
                ],
            }
        ]
    spec["Stop"] = [
        {
            "type": "command",
            "command": _wingman_hook_command("Stop", plugin_dir, python_exe),
            "timeout": 5,
        }
    ]
    spec["PreInvocation"] = [
        {
            "type": "command",
            "command": _wingman_hook_command("PreInvocation", plugin_dir, python_exe),
            "timeout": 5,
        }
    ]
    return {"wingman": spec}


def _wingman_source_dir() -> Path:
    return Path(__file__).resolve().parent / "plugin" / "wingman"


_WINGMAN_KILL_SWITCH = "disable: rm ~/.gemini/config/plugins/wingman"
_WINGMAN_HASHED_FILES = ("plugin.json", "hook.sh", "hook.py", "hooks.json", "skills/agy/SKILL.md")


def _file_sha256_or_none(path: Path):
    try:
        if path.is_file():
            return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        pass
    return None


def _wingman_hooks_text(profile: str, plugin_dir: Path = None, python_exe: str = None) -> str:
    return json.dumps(_wingman_hooks(profile, plugin_dir=plugin_dir, python_exe=python_exe),
                      indent=2, ensure_ascii=False) + "\n"


def _wingman_source_digest(profile: str, plugin_dir: Path = None, python_exe: str = None):
    """sha256 per file of what install-plugin would copy now (hooks.json generated), or None."""
    src = _wingman_source_dir()
    if not src.is_dir():
        return None
    out = {f: _file_sha256_or_none(src / f) for f in ("plugin.json", "hook.sh", "hook.py")}
    if all(v is None for v in out.values()):
        return None
    out["hooks.json"] = hashlib.sha256(
        _wingman_hooks_text(profile, plugin_dir=plugin_dir, python_exe=python_exe).encode("utf-8")
    ).hexdigest()
    out["skills/agy/SKILL.md"] = _file_sha256_or_none(_agy_skill_source())
    return out


def _wingman_copy_digest(copy_dir):
    """sha256 per file of an installed copy as it is on disk now, or None when dir unreadable."""
    if copy_dir is None:
        return None
    cdir = Path(copy_dir)
    if not cdir.is_dir():
        return None
    return {f: _file_sha256_or_none(cdir / f) for f in _WINGMAN_HASHED_FILES}


def _wingman_install_drift(ws: dict) -> dict:
    """Compare a managed install with its own install.json and with the repo source.

    `modified`: the copy's bytes differ from the sha256 recorded at install time.
    `outdated`: the repo would install different bytes for the same profile. Comparing
    content, not the git rev, keeps unrelated agy commits from reporting an update."""
    ij = ws.get("install_json") or {}
    recorded = ij.get("sha256") if isinstance(ij.get("sha256"), dict) else None
    actual = _wingman_copy_digest(ws.get("installed_dir"))
    source = _wingman_source_digest(
        ws.get("profile") or "default",
        plugin_dir=ws.get("installed_dir"),
        python_exe=ws.get("python_target") or sys.executable,
    )
    modified = bool(recorded is not None and actual is not None
                    and any(recorded[f] != actual.get(f) for f in recorded))
    outdated = bool(source is not None and actual is not None
                    and any(source[f] != actual.get(f) for f in source))
    return {"modified": modified, "outdated": outdated}
_WINGMAN_SELFTEST_CACHE = {}
_WINGMAN_HEALTH_CACHE = {}


def _is_under_dir(path: Path, parent: Path) -> bool:
    try:
        rp = path.resolve()
        rparent = parent.resolve()
        return rp != rparent and rp.is_relative_to(rparent)
    except (OSError, ValueError):
        return False


def _wingman_state() -> dict:
    """Inspect wingman plugin installation, config enablement, python interpreter, and metadata."""
    link_path = _plugins_dir() / "wingman"
    installed = (link_path / "plugin.json").is_file()
    is_symlink = link_path.is_symlink()
    installed_dir = None
    if installed:
        try:
            installed_dir = link_path.resolve()
        except OSError:
            installed_dir = None

    enabled = True
    try:
        cfg = json.loads(_antigravity_config().read_text(encoding="utf-8"))
        if isinstance(cfg, dict):
            plugins = cfg.get("plugins")
            if isinstance(plugins, dict):
                wm = plugins.get("wingman")
                if isinstance(wm, dict) and wm.get("enabled") is False:
                    enabled = False
    except (OSError, ValueError):
        pass

    wdir = _wingman_dir()
    python_ok = False
    python_target = ""
    try:
        lines = (wdir / "python").read_text(encoding="utf-8").splitlines()
        py_target = lines[0].strip() if lines else ""
        if py_target:
            python_target = py_target
            tp = Path(py_target).expanduser()
            python_ok = tp.is_file() and os.access(tp, os.X_OK)
    except (OSError, ValueError):
        python_ok = False

    retries = 0
    ev_file = wdir / "events.jsonl"
    try:
        if ev_file.is_file():
            for line in ev_file.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except (json.JSONDecodeError, ValueError):
                    continue
                if isinstance(obj, dict) and obj.get("event") == "continue":
                    retries += 1
    except OSError:
        pass

    under_wingman_plugin = bool(installed and is_symlink and _is_under_dir(link_path, wdir / "plugin"))
    install_json = None
    if installed_dir is not None:
        ij_path = installed_dir / "install.json"
        if ij_path.is_file():
            try:
                loaded_ij = json.loads(ij_path.read_text(encoding="utf-8"))
                if isinstance(loaded_ij, dict):
                    install_json = loaded_ij
            except (OSError, ValueError):
                install_json = None

    rev = str(install_json.get("rev") or "-") if install_json else "-"
    daemon_version = str(install_json.get("daemon_version") or "") if install_json else ""
    profile = ""
    if install_json and install_json.get("profile") in WINGMAN_PROFILES:
        profile = install_json["profile"]
    elif installed_dir is not None:
        hj_path = installed_dir / "hooks.json"
        if hj_path.is_file():
            try:
                hj = json.loads(hj_path.read_text(encoding="utf-8"))
                wm_hooks = hj.get("wingman") if isinstance(hj, dict) else None
                if isinstance(wm_hooks, dict):
                    profile = "scoped" if "PreToolUse" in wm_hooks else "default"
            except (OSError, ValueError):
                pass
    if not profile:
        profile = "default"

    return {
        "installed": installed,
        "enabled": enabled,
        "python_ok": python_ok,
        "python_target": python_target,
        "retries": retries,
        "installed_dir": installed_dir,
        "is_symlink": is_symlink,
        "under_wingman_plugin": under_wingman_plugin,
        "install_json": install_json,
        "rev": rev,
        "profile": profile,
        "daemon_version": daemon_version,
    }


def _consent_path() -> Path:
    return Path(os.environ.get("AGY_CONSENT") or "~/.agy/consent.json").expanduser()


def _has_grants_consent(consent_path=None) -> bool:
    p = Path(consent_path) if consent_path else _consent_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("wildcard_grants") is True


def _read_config_grants(path=None):
    """Read config.json and return (data, allow_list, error_str). Never modifies disk."""
    p = Path(path) if path else _antigravity_config()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, [], str(e)
    if not isinstance(data, dict):
        return None, [], "config root is not a JSON object"
    us = data.get("userSettings")
    if us is not None and not isinstance(us, dict):
        return None, [], "userSettings is not a JSON object"
    gpg = (us or {}).get("globalPermissionGrants")
    if gpg is not None and not isinstance(gpg, dict):
        return None, [], "globalPermissionGrants is not a JSON object"
    allow = (gpg or {}).get("allow")
    if allow is None:
        return data, [], None
    if not isinstance(allow, list):
        return None, [], "globalPermissionGrants.allow is not a list"
    return data, allow, None


def _backup_config(p: Path):
    """Create a dated backup of config.json alongside it before mutating."""
    if not p.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    bak = p.with_name(f"{p.name}.bak-{stamp}")
    n = 1
    while bak.exists():
        bak = p.with_name(f"{p.name}.bak-{stamp}-{n}")
        n += 1
    shutil.copy2(p, bak)
    os.chmod(bak, 0o600)
    return bak


def _write_json_atomic(p: Path, data: dict, preserve_mode: bool = False):
    p.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o600
    if preserve_mode:
        try:
            mode = stat.S_IMODE(p.stat().st_mode)
        except OSError:
            mode = 0o600
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".agy-tmp-", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False))
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _ensure_full_perm_grants(path=None) -> list:
    """Add the missing FULL_PERM_GRANTS to Antigravity's config with backup. Idempotent.

    Returns the grants it added. Never raises: an unreadable config only warns, because
    a dispatch must not fail over a convenience."""
    p = Path(path) if path else _antigravity_config()
    try:
        data, allow, err = _read_config_grants(p)
        if err is not None:
            raise ValueError(err)
        added = [g for g in FULL_PERM_GRANTS if g not in allow]
        if not added:
            return []
        target = (data.setdefault("userSettings", {})
                      .setdefault("globalPermissionGrants", {})
                      .setdefault("allow", []))
        target.extend(added)
        _backup_config(p)
        _write_json_atomic(p, data)
    except (OSError, ValueError, AttributeError, TypeError) as e:
        print(f"agy: could not ensure auto-approve grants in {p}: {e}", file=sys.stderr)
        return []
    print(f"agy: auto-approve grants added: {', '.join(added)}", file=sys.stderr)
    return added


def _wingman_cache_key(ws: dict):
    inst_dir = ws.get("installed_dir")
    file_sigs = []
    if inst_dir is not None:
        for name in ("plugin.json", "hooks.json", "hook.sh", "hook.py", "install.json", "skills/agy/SKILL.md"):
            fp = inst_dir / name
            try:
                st = fp.stat()
                file_sigs.append((name, st.st_mtime_ns, st.st_size))
            except OSError:
                file_sigs.append((name, None, None))
    py_file = _wingman_dir() / "python"
    try:
        pst = py_file.stat()
        py_sig = (pst.st_mtime_ns, pst.st_size)
    except OSError:
        py_sig = None
    return (
        str(_plugins_dir()),
        str(_wingman_dir()),
        str(_antigravity_config()),
        ws["installed"],
        ws["enabled"],
        ws["python_ok"],
        ws.get("python_target", ""),
        sys.executable,
        str(inst_dir or ""),
        ws["profile"],
        py_sig,
        tuple(file_sigs),
    )


def _wingman_selftest_cached(ws: dict = None):
    if ws is None:
        ws = _wingman_state()
    if not ws["installed"] or ws["installed_dir"] is None:
        return False, "wingman plugin is not installed"
    key = _wingman_cache_key(ws)
    if key in _WINGMAN_SELFTEST_CACHE:
        return _WINGMAN_SELFTEST_CACHE[key]
    py_target = ws.get("python_target") or ""
    if py_target and py_target != sys.executable:
        res = _wingman_selftest(ws["installed_dir"], ws["profile"], python_exe=py_target)
    else:
        res = _wingman_selftest(ws["installed_dir"], ws["profile"])
    _WINGMAN_SELFTEST_CACHE[key] = res
    return res


def _wingman_healthy() -> bool:
    ws = _wingman_state()
    if not (ws["installed"] and ws["enabled"] and ws["python_ok"]):
        return False
    key = _wingman_cache_key(ws)
    if key in _WINGMAN_HEALTH_CACHE:
        return _WINGMAN_HEALTH_CACHE[key]
    ok, _err = _wingman_selftest_cached(ws)
    result = bool(ok)
    _WINGMAN_HEALTH_CACHE[key] = result
    return result


def _check_perm_grants(in_scope: bool = True):
    """Apply FULL_PERM_GRANTS only when consent is recorded; otherwise warn once if absent."""
    if in_scope and _wingman_healthy() and _wingman_state().get("profile") == "scoped":
        return
    data, allow, err = _read_config_grants()
    missing = list(FULL_PERM_GRANTS) if err is not None else [g for g in FULL_PERM_GRANTS if g not in allow]
    if not missing:
        return
    if _has_grants_consent():
        _ensure_full_perm_grants()
        return
    _warn("wildcard grants absent; agent may stop at approval prompts (enable with: agy grants enable)")


def _cmd_grants_status():
    cp = _consent_path()
    cfg = _antigravity_config()
    consented = _has_grants_consent(cp)
    print(f"consent: {'recorded' if consented else 'not recorded'} ({cp})")
    data, allow, err = _read_config_grants(cfg)
    if err is not None:
        print(f"config:  {cfg} (unreadable: {err})")
        present = 0
        for g in FULL_PERM_GRANTS:
            print(f"  [ ] {g}")
    else:
        print(f"config:  {cfg}")
        present = 0
        for g in FULL_PERM_GRANTS:
            mark = "x" if g in allow else " "
            if mark == "x":
                present += 1
            print(f"  [{mark}] {g}")
    print(f"grants:  {present}/{len(FULL_PERM_GRANTS)} present")


def _cmd_grants_enable():
    _require_human_terminal("agy grants enable")
    cp = _consent_path()
    cfg = _antigravity_config()
    if cfg.exists():
        data, allow, err = _read_config_grants(cfg)
        if err is not None:
            die(f"refusing to modify unreadable config {cfg}: {err}", EXIT_ERR)
    else:
        data, allow = {}, []
    print(f"This will record consent in {cp} and add 6 global wildcard grants to {cfg}:")
    for g in FULL_PERM_GRANTS:
        print(f"  {g}")
    try:
        ans = input("Proceed? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        print("", file=sys.stderr)
        die("aborted; no changes made", EXIT_ERR)
    if ans.strip().lower() not in ("y", "yes"):
        die("aborted; no changes made", EXIT_ERR)
    _write_json_atomic(cp, {
        "wildcard_grants": True,
        "grants": list(FULL_PERM_GRANTS),
        "ts": _now_iso(),
    })
    bak = _backup_config(cfg) if cfg.exists() else None
    added = [g for g in FULL_PERM_GRANTS if g not in allow]
    if added or not cfg.exists():
        target = (data.setdefault("userSettings", {})
                      .setdefault("globalPermissionGrants", {})
                      .setdefault("allow", []))
        target.extend(added)
        _write_json_atomic(cfg, data)
    print(f"consent recorded: {cp}")
    if bak:
        print(f"backup: {bak}")
    if added:
        print(f"added grants: {', '.join(added)}")
    else:
        print("all 6 wildcard grants were already present")


def _cmd_grants_disable():
    cp = _consent_path()
    cfg = _antigravity_config()
    removed_consent = False
    if cp.exists():
        cp.unlink()
        removed_consent = True
    removed_grants = []
    bak = None
    if cfg.exists():
        data, allow, err = _read_config_grants(cfg)
        if err is not None:
            die(f"refusing to modify unreadable config {cfg}: {err}", EXIT_ERR)
        kept = [g for g in allow if g not in FULL_PERM_GRANTS]
        removed_grants = [g for g in allow if g in FULL_PERM_GRANTS]
        if removed_grants:
            bak = _backup_config(cfg)
            data["userSettings"]["globalPermissionGrants"]["allow"] = kept
            _write_json_atomic(cfg, data)
    print(f"consent: {'removed' if removed_consent else 'not present'} ({cp})")
    if bak:
        print(f"backup: {bak}")
    if removed_grants:
        print(f"removed grants: {', '.join(removed_grants)}")
    else:
        print("removed grants: none")


def cmd_grants(args):
    sub = getattr(args, "grants_cmd", None)
    if sub == "enable":
        return _cmd_grants_enable()
    if sub == "disable":
        return _cmd_grants_disable()
    return _cmd_grants_status()


def _require_yes(args, action: str, why="drives an autonomous Antigravity agent and spends Gemini quota"):
    if not args.yes:
        die(f"'{action}' {why}.\n"
            "Re-run with --yes to confirm.", EXIT_ERR)


def cmd_new(args):
    _require_yes(args, "agy new")
    max_inv = getattr(args, "max_invocations", None)
    if max_inv is not None and max_inv < 1:
        die("--max-invocations must be >= 1", EXIT_ERR)
    d = discover()
    # Before anything is written or dispatched: an unknown id would silently run Flash.
    cat, expected = _check_model(args.model, getattr(args, "allow_fallback", False), d)
    if max_inv is not None and not _wingman_healthy():
        _warn("--max-invocations has no enforcement because wingman is not healthy "
              "(install/check with: agy setup)")
    _check_perm_grants()
    # new-conversation needs the workspace's projectId (a UUID the app assigns).
    # Explicit --project wins; otherwise resolve it from --workspace (or cwd).
    # Design rule: the DEFAULT dispatch workspace is ALWAYS the clean
    # sandbox — agents are never born inside a real project (or the registered $HOME
    # workspace!) by accident. Dispatch from anywhere; the agent's terminal reaches any
    # path (the native wildcard grants of _ensure_full_perm_grants answer the prompts).
    # Explicit escapes: --here (use the cwd's workspace), --workspace PATH, --project UUID,
    # or ANTIGRAVITY_PROJECT_ID.
    project = args.project or os.environ.get("ANTIGRAVITY_PROJECT_ID")
    if project:
        workspace = args.workspace or os.getcwd()
    elif args.workspace:
        workspace = args.workspace
        project = _project_for_workspace(d, workspace)
    elif args.here:
        workspace = os.getcwd()
        project = _project_for_workspace(d, workspace)
    else:
        workspace = os.environ.get("AGY_SANDBOX_WORKSPACE",
                                   os.path.expanduser("~/agy-sandbox"))
        project = _project_for_workspace(d, workspace)
        if project:
            print(f"agy: dispatching in the clean sandbox ({workspace}) — use --here "
                  f"for the cwd's workspace", file=sys.stderr)
        else:
            project = "outside-of-project"
            print(f"agy: no project for sandbox ({workspace}); falling back to "
                  f"--project outside-of-project", file=sys.stderr)
    if not project:
        die("could not resolve an Antigravity projectId for\n"
            f"  {os.path.realpath(workspace)}\n"
            "Open that folder once in the Antigravity app (so it gets a project),\n"
            "or pass --project <uuid> (see the id in `agy show <conv>` of that workspace).",
            EXIT_ERR)
    env_extra = {"ANTIGRAVITY_PROJECT_ID": project}
    cmd = ["new-conversation", f"--model={args.model}"]
    if args.title:
        cmd.append(f"--title={args.title}")
    cmd.append(args.prompt)
    raw, kind, err = _agentapi(d.port, d.token, cmd, timeout=60, extra_env=env_extra)
    if err or kind != "ok":
        die(err or _short_err(raw), _exit_code_for(kind))
    _die_on_app_error(raw)
    _print_json(raw)
    conv = _conversation_id(raw)
    if not conv:
        _warn("warning: the reply carries no conversationId, so the model that ran "
              "cannot be verified")
        sys.exit(EXIT_UNVERIFIED)
    print(f"\nfollow it:  agy tail {conv[:8]} -f", file=sys.stderr)
    # Record dispatch immediately before verification polling so an interrupted or failed
    # verification never leaves a running conversation outside the ledger.
    dispatched = {
        "ts": _now_iso(),
        "event": "dispatched",
        "conversationId": conv,
        "requested_model": args.model,
        "ran_model": None,
        "title": args.title or "",
        "project": project,
    }
    if max_inv is not None:
        dispatched["max_invocations"] = max_inv
    _record_ledger_event(dispatched)
    if getattr(args, "keep", False):
        _record_ledger_event({
            "ts": _now_iso(),
            "event": "kept",
            "conversationId": conv,
            "reason": "--keep at dispatch",
        })
    ran = None
    code = EXIT_OK
    if not getattr(args, "no_verify", False):
        ran, verify_err = _await_ran_model(d, conv, getattr(args, "verify_timeout", 60))
        if ran is None:
            if verify_err:
                _warn(f"warning: could not verify model that ran ({verify_err}); "
                      f"check later with: agy show {conv[:8]}")
            else:
                _warn(f"warning: no model reported within {getattr(args, 'verify_timeout', 60)}s; "
                      f"check later with: agy show {conv[:8]}")
            code = EXIT_UNVERIFIED
        else:
            code = _report_ran(args.model, expected, ran, cat)
    _record_ledger_event({
        "ts": _now_iso(),
        "event": "verified" if ran is not None else "unverified",
        "conversationId": conv,
        "ran_model": ran[0] if ran else None,
    })
    if code:
        sys.exit(code)


_CONV_ID_KEYS = ("conversationId", "cascadeId")


def _extract_conv_id(obj, depth=0) -> str:
    if depth > 6:
        return ""
    if isinstance(obj, dict):
        for key in _CONV_ID_KEYS:
            val = obj.get(key)
            if isinstance(val, str):
                cand = val.strip()
                if _UUID_RE.match(cand):
                    return cand
        for v in obj.values():
            if isinstance(v, (dict, list)):
                found = _extract_conv_id(v, depth + 1)
                if found:
                    return found
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                found = _extract_conv_id(item, depth + 1)
                if found:
                    return found
    return ""


def _conversation_id(raw: str) -> str:
    """Extract and UUID-validate conversationId/cascadeId from top-level or nested agentapi JSON."""
    try:
        j = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return ""
    return _extract_conv_id(j)


def cmd_send(args):
    _require_yes(args, "agy send")
    # agentapi accepts any string as a recipient: a short prefix silently creates an
    # "undelivered" mailbox in brain/<prefix>/ and the message never reaches the agent.
    if not _is_valid_uuid(args.recipient):
        args.recipient = _resolve_conv(args.recipient)
    in_scope = any(
        e.get("conversationId") == args.recipient and not e.get("deleted")
        for e in _read_ledger()
    )
    _check_perm_grants(in_scope=in_scope)
    d = discover()
    verify = not getattr(args, "no_verify", False)
    before = 0
    history_err = ""
    if verify:
        # The new turn's model is the first generator call AFTER the ones already there.
        ran_before, verr = _generator_models(d, args.recipient)
        if verr:
            _warn(f"note: cannot read the model history of {args.recipient} ({verr}); "
                  "the model that answers will not be verified")
            history_err = verr
            verify = False
        before = len(ran_before)
    cmd = ["send-message"]
    if args.title:
        cmd.append(f"--title={args.title}")
    cmd += [args.recipient, args.content]
    raw, kind, err = _agentapi(d.port, d.token, cmd, timeout=60)
    if err or kind != "ok":
        die(err or _short_err(raw), _exit_code_for(kind))
    _die_on_app_error(raw)
    _print_json(raw)
    if history_err:
        sys.exit(EXIT_UNVERIFIED)
    if not verify:
        return
    conv = _conversation_id(raw) or args.recipient
    ran, verify_err = _await_ran_model(d, conv, getattr(args, "verify_timeout", 60), skip=before)
    if ran is None:
        if verify_err:
            _warn(f"warning: could not verify model that ran ({verify_err}); "
                  f"check later with: agy show {conv[:8]}")
        else:
            _warn(f"warning: no new model call within {getattr(args, 'verify_timeout', 60)}s; "
                  f"check later with: agy show {conv[:8]}")
        sys.exit(EXIT_UNVERIFIED)
    requested, expected, cat = _send_expectation(d, conv)
    if requested is None:
        _warn(f"ran: {ran[1] or '?'} ({ran[0]})")
        return
    code = _report_ran(requested, expected, ran, cat)
    if code:
        sys.exit(code)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ledger_path() -> Path:
    return Path(os.environ.get("AGY_LEDGER", "~/.agy/ledger.jsonl")).expanduser()


@contextlib.contextmanager
def _windows_sidecar_lock(p: Path):
    with open(p.with_name(p.name + ".lock"), "a+b") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _ledger_lock(p: Path):
    """Hold an exclusive flock on the live ledger inode across reads/writes/replaces."""
    p.parent.mkdir(parents=True, exist_ok=True)
    if IS_WINDOWS:
        # Windows cannot replace a file that is open, so the lock lives on a sidecar
        # and callers close the ledger handle before os.replace.
        with _windows_sidecar_lock(p):
            f = open(p, "a+", encoding="utf-8")
            try:
                yield f
            finally:
                f.close()
        return
    while True:
        f = open(p, "a+", encoding="utf-8")
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            st_fd = os.fstat(f.fileno())
            st_path = os.stat(p)
            if (st_fd.st_dev, st_fd.st_ino) == (st_path.st_dev, st_path.st_ino):
                break
        except FileNotFoundError:
            pass
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()
    try:
        yield f
    finally:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        finally:
            f.close()


def _parse_ledger_lines(text: str, p: Path) -> list:
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            _warn(f"warning: ignoring malformed ledger line {lineno} in {p}")
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _fold_ledger(rows: list) -> list:
    """Fold per-conversationId events (and legacy whole-entry lines) into one dict per id."""
    folded = {}
    anon = []
    for obj in rows:
        cid = str(obj.get("conversationId") or "")
        if not cid:
            anon.append(dict(obj))
            continue
        cur = folded.get(cid)
        ev = obj.get("event")
        if cur is None:
            cur = dict(obj)
            folded[cid] = cur
        else:
            if ev == "dispatched" or "event" not in obj:
                for k, v in obj.items():
                    if k == "ts" and cur.get("ts"):
                        continue
                    if v is not None or k not in cur:
                        cur[k] = v
            else:
                if obj.get("ran_model") is not None:
                    cur["ran_model"] = obj["ran_model"]
                for k in ("requested_model", "planned_model", "title", "project"):
                    if obj.get(k) and not cur.get(k):
                        cur[k] = obj[k]
                if obj.get("max_invocations") is not None and cur.get("max_invocations") is None:
                    cur["max_invocations"] = obj["max_invocations"]
                if ev and ev not in ("kept", "unkept"):
                    cur["event"] = ev
            if obj.get("adopted"):
                cur["adopted"] = True
        if ev == "verified":
            cur["verified"] = True
        elif ev == "unverified":
            cur["verified"] = False
        elif ev == "kept":
            cur["kept"] = True
            cur["keep_reason"] = str(obj.get("reason") or "")
        elif ev == "unkept":
            cur["kept"] = False
            cur["keep_reason"] = ""
        if obj.get("deleted") or ev in ("deleted", "reconciled"):
            cur["deleted"] = True
        if obj.get("reconciled") or ev == "reconciled":
            cur["deleted"] = True
            cur["reconciled"] = True
    return list(folded.values()) + anon


def _read_ledger() -> list:
    """Read ledger.jsonl and fold events per conversationId, tolerating legacy lines."""
    p = _ledger_path()
    if not p.is_file():
        return []
    if IS_WINDOWS:
        with _windows_sidecar_lock(p):
            text = p.read_text(encoding="utf-8", errors="replace")
        return _fold_ledger(_parse_ledger_lines(text, p))
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_SH)
        try:
            text = f.read()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return _fold_ledger(_parse_ledger_lines(text, p))


def _rewrite_ledger_under_lock(mutate_fn):
    p = _ledger_path()
    with _ledger_lock(p) as f:
        f.seek(0)
        rows = _parse_ledger_lines(f.read(), p)
        if mutate_fn(rows):
            tmp = p.with_name(p.name + ".agy-tmp")
            tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows), encoding="utf-8")
            if IS_WINDOWS:
                f.close()
            os.replace(tmp, p)


def _append_ledger(entry: dict):
    p = _ledger_path()
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with _ledger_lock(p) as f:
        f.write(line)
        f.flush()


def _record_ledger_event(entry: dict):
    try:
        _append_ledger(entry)
    except OSError as e:
        _warn(f"warning: could not write ledger {_ledger_path()}: {e}")


def _send_expectation(d: Daemon, conv: str):
    """(requested, expected, catalog) for a conversation agy dispatched itself, from the
    ledger; (None, None, None) when agy has no record of what was asked for."""
    requested = None
    for entry in reversed(_read_ledger()):
        if entry.get("conversationId") == conv and not entry.get("deleted"):
            requested = entry.get("requested_model") or entry.get("planned_model") or None
            break
    if not requested:
        return None, None, None
    cat, _why = _catalog(d)
    expected = (cat or {}).get("tiers", {}).get(requested) if requested in TIERS else requested
    return requested, expected, cat


def _resolve_adopt_id(raw_id: str, daemon: Daemon, daemon_ids: set) -> str:
    disk_ids = {cid for cid, _fmt, _p in _conversations()}
    all_ids = sorted(disk_ids | daemon_ids)
    if raw_id in all_ids:
        return raw_id
    matches = [i for i in all_ids if i.startswith(raw_id)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        die(f"'{raw_id}' is ambiguous: {', '.join(m[:12] for m in matches)}")
    if len(raw_id) >= 32:
        data, kind, _detail = _rpc("GetConversationMetadata", {"conversationId": raw_id}, daemon)
        if kind == "ok" and data is not None:
            return raw_id
    die(f"no conversation matches '{raw_id}' (see: agy ls)")


def _ledger_entry_flags(e: dict) -> list:
    flags = []
    if e.get("adopted"):
        flags.append("adopted")
    if e.get("kept"):
        flags.append("kept")
    if e.get("deleted"):
        flags.append("deleted")
    if e.get("reconciled"):
        flags.append("reconciled")
    if not e.get("deleted") and not e.get("adopted") and (
        e.get("verified") is False or e.get("event") == "dispatched"
    ):
        flags.append("unverified")
    return flags


def _cmd_ledger_list(as_json: bool = False):
    entries = _read_ledger()
    if as_json:
        rows = []
        for e in entries:
            flags = _ledger_entry_flags(e)
            row = dict(e)
            row["flags"] = flags
            row["status"] = ",".join(flags) or "active"
            rows.append(row)
        print(json.dumps({"path": str(_ledger_path()), "entries": rows}, indent=2, ensure_ascii=False))
        return
    if not entries:
        print(f"ledger is empty ({_ledger_path()})")
        return
    print(f"{'ID':<14} {'TS':<20} {'REQUESTED':<24} {'RAN':<24} {'FLAGS':<16} TITLE")
    for e in entries:
        cid = str(e.get("conversationId") or "?")
        ts = str(e.get("ts") or "")[:19].replace("T", " ")
        req_val = e.get("requested_model")
        if req_val:
            req = str(req_val)[:24]
        elif e.get("planned_model"):
            req = f"plan:{e['planned_model']}"[:24]
        else:
            req = "-"
        ran = str(e.get("ran_model") or "-")[:24]
        flags = _ledger_entry_flags(e)
        flag_s = ",".join(flags) or "active"
        title = str(e.get("title") or "")[:40]
        print(f"{cid[:12]:<14} {ts:<20} {req:<24} {ran:<24} {flag_s:<16} {title}")


def _cmd_ledger_adopt(ids: list, as_json: bool = False):
    d = discover()
    traj_data, _tkind, _tdet = _rpc("GetAllCascadeTrajectories", {}, d)
    traj_map = (_unwrap(traj_data).get("trajectorySummaries") or {}) if traj_data else {}
    search_data, _skind, _sdet = _rpc("SearchConversations", {"query": "", "limit": 200}, d)
    search_map = {}
    for item in (_unwrap(search_data).get("results") or []) if search_data else []:
        if isinstance(item, dict) and item.get("cascadeId"):
            search_map[str(item["cascadeId"])] = item
    daemon_ids = set(traj_map.keys()) | set(search_map.keys())

    cat, _cwhy = _catalog(d)
    enum_to_id = {}
    for mid, info in ((cat or {}).get("models") or {}).items():
        if info.get("enum") and not info.get("disabled"):
            enum_to_id.setdefault(info["enum"], mid)

    existing = _read_ledger()
    known_ids = {str(e.get("conversationId") or "") for e in existing}
    adopted = []
    for raw_id in ids:
        cid = _resolve_adopt_id(raw_id, d, daemon_ids)
        if cid in known_ids:
            _warn(f"already in ledger: {cid}")
            continue
        meta_data, _mkind, _mdet = _rpc("GetConversationMetadata", {"conversationId": cid}, d)
        mu = _unwrap(meta_data)
        meta = (mu.get("conversationMetadata") or {}).get("metadata") or mu.get("metadata") or {}
        if not isinstance(meta, dict):
            meta = {}
        project = str(meta.get("projectId") or "")
        ts = str(meta.get("createdAt") or "") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        plan_enum = str((((meta.get("staticConfig") or {}).get("cascadeConfig") or {})
                         .get("plannerConfig") or {}).get("planModel") or "")
        planned_model = enum_to_id.get(plan_enum) or plan_enum or None
        ran_list, _rerr = _generator_models(d, cid)
        ran_model = ran_list[0][0] if ran_list else None
        tinfo = traj_map.get(cid) or {}
        sinfo = search_map.get(cid) or {}
        ann = tinfo.get("annotations") if isinstance(tinfo.get("annotations"), dict) else {}
        title = str(ann.get("title") or tinfo.get("summary") or sinfo.get("title") or "")
        entry = {
            "ts": ts,
            "conversationId": cid,
            "requested_model": None,
            "planned_model": planned_model,
            "ran_model": ran_model,
            "title": title,
            "project": project,
            "adopted": True,
        }
        _append_ledger(entry)
        known_ids.add(cid)
        adopted.append(entry)
        if not as_json:
            print(f"adopted {cid} ({title or 'untitled'})")
    if as_json:
        print(json.dumps({"adopted": adopted}, indent=2, ensure_ascii=False))


def _reconcile_ledger(entries: list, records: dict) -> list:
    """Mark active ledger entries absent from both daemon listings and brain/ as deleted+reconciled."""
    reconciled = []
    target_ids = set()
    for e in entries:
        cid = str(e.get("conversationId") or "")
        if not cid or e.get("deleted") or not _is_valid_uuid(cid):
            continue
        bdir = _brain_dir(cid)
        if cid in records or bdir.exists() or bdir.is_symlink():
            continue
        e["deleted"] = True
        e["reconciled"] = True
        target_ids.add(cid)
        reconciled.append(e)
    if target_ids:
        def _mutate(rows):
            changed = False
            for r in rows:
                if str(r.get("conversationId") or "") in target_ids and not (
                    r.get("deleted") and r.get("reconciled")
                ):
                    r["deleted"] = True
                    r["reconciled"] = True
                    changed = True
            return changed
        _rewrite_ledger_under_lock(_mutate)
    return reconciled


def _cmd_ledger_reconcile(as_json: bool = False):
    entries = _read_ledger()
    if not entries:
        if as_json:
            print(json.dumps({"reconciled": []}, indent=2, ensure_ascii=False))
        else:
            print(f"ledger is empty ({_ledger_path()})")
        return
    if not any(e.get("conversationId") and not e.get("deleted") for e in entries):
        if as_json:
            print(json.dumps({"reconciled": []}, indent=2, ensure_ascii=False))
        else:
            print("ledger is up to date (0 reconciled)")
        return
    d = discover()
    records, kind, detail, (had_traj, had_search) = _daemon_trajectories(d)
    if records is None:
        die(f"cannot read conversation listings from daemon ({kind}): {detail}", _exit_code_for(kind))
    if not (had_traj and had_search):
        die("cannot reconcile: both GetAllCascadeTrajectories and SearchConversations must succeed", EXIT_ERR)
    reconciled = _reconcile_ledger(entries, records)
    if as_json:
        print(json.dumps({"reconciled": reconciled}, indent=2, ensure_ascii=False))
        return
    for e in reconciled:
        cid = str(e.get("conversationId") or "")
        print(f"reconciled {cid} ({e.get('title') or 'untitled'})")
    if not reconciled:
        print("ledger is up to date (0 reconciled)")


def _resolve_ledger_id(raw_id: str, entries: list) -> str:
    """Resolve a full UUID or >=8-char prefix against non-deleted ledger entries."""
    raw = raw_id.strip()
    if len(raw) < 8:
        die(f"id '{raw_id}' is too short (need a full UUID or at least 8 characters)", EXIT_ERR)
    active_ids = [str(e.get("conversationId") or "") for e in entries
                  if e.get("conversationId") and not e.get("deleted")]
    deleted_ids = [str(e.get("conversationId") or "") for e in entries
                   if e.get("conversationId") and e.get("deleted")]
    low = raw.lower()
    exact = [i for i in active_ids if i.lower() == low]
    if exact:
        return exact[0]
    matches = [i for i in active_ids if i.lower().startswith(low)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        die(f"'{raw_id}' is ambiguous: {', '.join(m[:12] for m in matches)}", EXIT_ERR)
    del_matches = [i for i in deleted_ids if i.lower() == low or i.lower().startswith(low)]
    if len(del_matches) == 1:
        die(f"conversation '{del_matches[0]}' is deleted in ledger", EXIT_ERR)
    if del_matches:
        die(f"'{raw_id}' matches only deleted ledger conversations: "
            f"{', '.join(m[:12] for m in del_matches)}", EXIT_ERR)
    die(f"no active ledger conversation matches '{raw_id}' (see: agy ledger)", EXIT_ERR)


def _cmd_ledger_keep(ids: list, keep: bool, reason: str = "", as_json: bool = False):
    entries = _read_ledger()
    by_id = {str(e.get("conversationId") or ""): e for e in entries if e.get("conversationId")}
    resolved = []
    for raw_id in ids:
        cid = _resolve_ledger_id(raw_id, entries)
        if cid not in resolved:
            resolved.append(cid)
    ev = "kept" if keep else "unkept"
    updated = []
    for cid in resolved:
        row = {"ts": _now_iso(), "event": ev, "conversationId": cid}
        if keep:
            row["reason"] = reason
        _append_ledger(row)
        updated.append(row)
        if not as_json:
            title = str((by_id.get(cid) or {}).get("title") or "") or "untitled"
            if keep and reason:
                print(f"kept {cid} ({title}) — {reason}")
            else:
                print(f"{ev} {cid} ({title})")
    if as_json:
        print(json.dumps({"event": ev, "entries": updated}, indent=2, ensure_ascii=False))


def cmd_ledger(args):
    as_json = bool(getattr(args, "json", False))
    if getattr(args, "ledger_cmd", None) == "adopt":
        return _cmd_ledger_adopt(args.ids, as_json=as_json)
    if getattr(args, "ledger_cmd", None) == "reconcile":
        return _cmd_ledger_reconcile(as_json=as_json)
    if getattr(args, "ledger_cmd", None) == "keep":
        return _cmd_ledger_keep(args.ids, keep=True, reason=args.reason, as_json=as_json)
    if getattr(args, "ledger_cmd", None) == "unkeep":
        return _cmd_ledger_keep(args.ids, keep=False, as_json=as_json)
    return _cmd_ledger_list(as_json=as_json)


# --------------------------------------------------------------------------- gc

def _parse_older_than(spec: str) -> timedelta:
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([hdHD])\s*$", str(spec or ""))
    if not m:
        die(f"invalid --older-than '{spec}' (expected e.g. 12h or 3d)", EXIT_ERR)
    val = float(m.group(1))
    unit = m.group(2).lower()
    return timedelta(days=val) if unit == "d" else timedelta(hours=val)


def _parse_iso(ts: str):
    if not ts:
        return None
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    s = re.sub(
        r"\.(\d+)(?=(?:[+-]\d{2}:?\d{2})?$)",
        lambda m: "." + (m.group(1) + "000000")[:6],
        s,
    )
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _format_age(secs: int) -> str:
    days, rem = divmod(max(0, secs), 86400)
    hours, rem = divmod(rem, 3600)
    mins = rem // 60
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {mins}m"
    return f"{mins}m"


def _dir_bytes(path: Path) -> int:
    if not path.exists() or path.is_symlink():
        return 0
    if path.is_file():
        return path.lstat().st_size
    total = 0
    for p in path.rglob("*"):
        if not p.is_symlink() and p.is_file():
            total += p.lstat().st_size
    return total


def _is_idle_status(status: str) -> bool:
    return status in ("CASCADE_RUN_STATUS_IDLE", "IDLE")


def _is_active_status(status: str) -> bool:
    return status in (
        "CASCADE_RUN_STATUS_RUNNING", "RUNNING",
        "CASCADE_RUN_STATUS_BUSY", "BUSY",
        "CASCADE_RUN_STATUS_CANCELING", "CANCELING",
    )


def _daemon_trajectories(daemon: Daemon):
    """Merge GetAllCascadeTrajectories and SearchConversations: (records, kind, detail, flags)."""
    traj_data, tkind, tdet = _rpc("GetAllCascadeTrajectories", {}, daemon)
    search_data, skind, sdet = _rpc("SearchConversations", {"query": "", "limit": 200}, daemon)
    if traj_data is None and search_data is None:
        return None, tkind, tdet, (False, False)
    records = {}
    if traj_data is not None:
        summaries = _unwrap(traj_data).get("trajectorySummaries") or {}
        if isinstance(summaries, dict):
            for cid, info in summaries.items():
                if not isinstance(info, dict):
                    continue
                ann = info.get("annotations") if isinstance(info.get("annotations"), dict) else {}
                tm = info.get("trajectoryMetadata") if isinstance(info.get("trajectoryMetadata"), dict) else {}
                depth = tm.get("nestingDepth")
                is_subagent = (isinstance(depth, int) and depth >= 1) or bool(
                    tm.get("subagentSpec") or info.get("subagentSpec")
                )
                records[str(cid)] = {
                    "status": str(info.get("status") or ""),
                    "lastModifiedTime": str(info.get("lastModifiedTime") or ""),
                    "title": str(ann.get("title") or info.get("summary") or ""),
                    "parent": str(tm.get("parentConversationId") or info.get("parentConversationId") or ""),
                    "depth": depth if isinstance(depth, int) else 0,
                    "is_subagent": is_subagent,
                    "starred": bool(ann.get("starred") or info.get("starred")),
                    "pinned": bool(ann.get("pinned") or info.get("pinned")),
                }
    if search_data is not None:
        results = _unwrap(search_data).get("results") or []
        if isinstance(results, list):
            for item in results:
                if not isinstance(item, dict) or not item.get("cascadeId"):
                    continue
                cid = str(item["cascadeId"])
                item_ann = item.get("annotations") if isinstance(item.get("annotations"), dict) else {}
                item_tm = item.get("trajectoryMetadata") if isinstance(item.get("trajectoryMetadata"), dict) else {}
                item_starred = bool(item_ann.get("starred") or item.get("starred"))
                item_pinned = bool(item_ann.get("pinned") or item.get("pinned"))
                depth = item.get("nestingDepth") if isinstance(item.get("nestingDepth"), int) else item_tm.get("nestingDepth")
                item_subagent = (isinstance(depth, int) and depth >= 1) or bool(
                    item_tm.get("subagentSpec") or item.get("subagentSpec")
                )
                rec = records.get(cid)
                if rec is None:
                    records[cid] = {
                        "status": str(item.get("status") or ""),
                        "lastModifiedTime": str(item.get("lastModifiedTime") or ""),
                        "title": str(item.get("title") or item_ann.get("title") or ""),
                        "parent": str(item_tm.get("parentConversationId") or item.get("parentConversationId") or ""),
                        "depth": depth if isinstance(depth, int) else 0,
                        "is_subagent": item_subagent,
                        "starred": item_starred,
                        "pinned": item_pinned,
                    }
                else:
                    if not rec["status"] and item.get("status"):
                        rec["status"] = str(item["status"])
                    if not rec["lastModifiedTime"] and item.get("lastModifiedTime"):
                        rec["lastModifiedTime"] = str(item["lastModifiedTime"])
                    if not rec["title"] and (item.get("title") or item_ann.get("title")):
                        rec["title"] = str(item.get("title") or item_ann.get("title"))
                    if not rec["parent"] and (item_tm.get("parentConversationId") or item.get("parentConversationId")):
                        rec["parent"] = str(item_tm.get("parentConversationId") or item.get("parentConversationId"))
                    if item_subagent:
                        rec["is_subagent"] = True
                    if item_starred:
                        rec["starred"] = True
                    if item_pinned:
                        rec["pinned"] = True
    return records, "ok", "", (traj_data is not None, search_data is not None)


def _sort_children_first(candidates: list, records: dict):
    """Topological order placing subagent children before their parents."""
    cand_by_id = {c["id"]: c for c in candidates}
    children_of = {cid: [] for cid in cand_by_id}
    for cid in cand_by_id:
        parent = (records.get(cid) or {}).get("parent") or ""
        if parent in cand_by_id and parent != cid:
            children_of[parent].append(cid)
    ordered, seen, visiting = [], set(), set()

    def visit(cid):
        if cid in seen or cid in visiting:
            return
        visiting.add(cid)
        for ch in sorted(children_of[cid], key=lambda x: (-cand_by_id[x]["depth"], x)):
            visit(ch)
        visiting.remove(cid)
        seen.add(cid)
        ordered.append(cand_by_id[cid])

    for cid in sorted(cand_by_id, key=lambda x: (-cand_by_id[x]["depth"], x)):
        visit(cid)
    return ordered, children_of


def _revalidate_gc_candidate(daemon: Daemon, cid: str):
    """Re-check live status and starred/pinned state immediately before DeleteCascadeTrajectory."""
    tdata, tkind, tdet = _rpc("GetAllCascadeTrajectories", {}, daemon)
    if tkind != "ok" or tdata is None:
        return False, f"re-check GetAllCascadeTrajectories failed ({tkind}): {tdet}"
    summaries = _unwrap(tdata).get("trajectorySummaries") or {}
    if not isinstance(summaries, dict) or cid not in summaries or not isinstance(summaries[cid], dict):
        return False, f"{cid} missing from GetAllCascadeTrajectories on re-check"
    info = summaries[cid]
    ann = info.get("annotations") if isinstance(info.get("annotations"), dict) else {}
    if ann.get("starred") or ann.get("pinned") or info.get("starred") or info.get("pinned"):
        return False, f"{cid} is now starred/pinned"
    status = str(info.get("status") or "")
    if not _is_idle_status(status):
        return False, f"{cid} status changed to {status or 'unknown'}"
    return True, ""


def _confirm_trajectory_gone(daemon: Daemon, cid: str, had_traj: bool, had_search: bool,
                             timeout: float = 20.0):
    if had_traj:
        t2, tkind, tdet = _rpc("GetAllCascadeTrajectories", {}, daemon)
        if tkind != "ok" or t2 is None:
            return False, f"re-list GetAllCascadeTrajectories failed ({tkind}): {tdet}"
        summaries = _unwrap(t2).get("trajectorySummaries") or {}
        if isinstance(summaries, dict) and cid in summaries:
            return False, f"{cid} still present in GetAllCascadeTrajectories"
    # SearchConversations is an eventually consistent index; poll until the id drops or timeout.
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        s2, skind, sdet = _rpc("SearchConversations", {"query": "", "limit": 200}, daemon)
        if skind == "ok" and s2 is not None:
            s_ids = {str(x.get("cascadeId") or "")
                     for x in (_unwrap(s2).get("results") or []) if isinstance(x, dict)}
            if cid not in s_ids:
                return True, ""
            left = deadline - time.monotonic()
            if left <= 0:
                return False, f"{cid} still present in SearchConversations"
            time.sleep(min(1.0, left))
            continue
        if had_search:
            return False, f"re-list SearchConversations failed ({skind}): {sdet}"
        if not had_traj:
            return False, f"re-list failed ({skind}): {sdet}"
        return True, ""


def _mark_ledger_deleted(cid: str):
    def _mutate(rows):
        changed = False
        for e in rows:
            if e.get("conversationId") == cid and not e.get("deleted"):
                e["deleted"] = True
                changed = True
        return changed
    _rewrite_ledger_under_lock(_mutate)


def cmd_gc(args):
    cutoff_delta = _parse_older_than(args.older_than)
    entries = _read_ledger()
    ledger_map = {}
    for e in entries:
        cid = str(e.get("conversationId") or "")
        if cid and not e.get("deleted"):
            ledger_map[cid] = e
    if not ledger_map:
        print("no active ledger conversations eligible for gc")
        return

    d = discover()
    records, kind, detail, (had_traj, had_search) = _daemon_trajectories(d)
    if records is None:
        die(f"cannot read conversation statuses from daemon ({kind}): {detail}", _exit_code_for(kind))

    if had_traj and had_search:
        for e in _reconcile_ledger(entries, records):
            cid = str(e.get("conversationId") or "")
            ledger_map.pop(cid, None)
            print(f"reconciled {cid} ({e.get('title') or 'untitled'})")

    # Subagents (e.g. `image-generator`) are spawned by an agent, not by agy, so they never
    # get a ledger line. They belong to agy when an ancestor is in the ledger: adopt them
    # here, or deleting the parent would orphan them for good. The status and age filters
    # below still apply to them, exactly as to ledger ids.
    for rid, rec in records.items():
        if rid in ledger_map or not _is_valid_uuid(rid) or not rec.get("is_subagent"):
            continue
        seen, parent = {rid}, rec.get("parent") or ""
        while parent and parent not in seen and parent not in ledger_map:
            prec = records.get(parent)
            if not prec or not prec.get("is_subagent"):
                parent = ""
                break
            seen.add(parent)
            parent = prec.get("parent") or ""
        if parent in ledger_map:
            ledger_map[rid] = {"conversationId": rid, "title": rec.get("title") or "",
                               "via_parent": parent}

    now = datetime.now(timezone.utc)
    eligible = {}
    skipped = []
    too_young = 0
    for cid, entry in ledger_map.items():
        title = str(entry.get("title") or "")
        if entry.get("kept"):
            title = str(entry.get("title") or (records.get(cid) or {}).get("title") or "")
            reason = str(entry.get("keep_reason") or "").strip()
            msg = f"kept in ledger ({reason})" if reason else "kept in ledger"
            skipped.append((cid, title, msg))
            continue
        if not _is_valid_uuid(cid):
            skipped.append((cid, title, "invalid UUID"))
            continue
        rec = records.get(cid)
        if not rec:
            skipped.append((cid, title, "not in daemon listings (status unknown)"))
            continue
        title = str(entry.get("title") or rec.get("title") or "")
        if rec.get("starred") and rec.get("pinned"):
            skipped.append((cid, title, "starred and pinned"))
            continue
        if rec.get("starred"):
            skipped.append((cid, title, "starred"))
            continue
        if rec.get("pinned"):
            skipped.append((cid, title, "pinned"))
            continue
        if not rec["status"]:
            skipped.append((cid, title, "not loaded / status unknown"))
            continue
        if not _is_idle_status(rec["status"]):
            skipped.append((cid, title, f"status {rec['status']}"))
            continue
        lm = _parse_iso(rec["lastModifiedTime"])
        if lm is None:
            skipped.append((cid, title, f"unparseable date ({rec['lastModifiedTime'] or 'missing'})"))
            continue
        age = now - lm
        if age < cutoff_delta:
            too_young += 1
            continue
        eligible[cid] = (entry, rec, age)

    # Never delete a parent/ancestor if any known descendant will not be deleted in this run
    # (whether active, too young, starred, status unknown, or not owned by this run).
    blocked_parents = {}
    for rid, rec in records.items():
        if rid in eligible:
            continue
        desc_active = _is_active_status(rec.get("status") or "")
        seen = {rid}
        parent = rec.get("parent") or ""
        while parent and parent not in seen:
            seen.add(parent)
            if desc_active:
                blocked_parents[parent] = f"parent blocked by active descendant {rid[:12]}"
            elif parent not in blocked_parents:
                blocked_parents[parent] = f"parent blocked by non-deleted descendant {rid[:12]}"
            parent = (records.get(parent) or {}).get("parent") or ""

    candidates = []
    for cid, (entry, rec, age) in eligible.items():
        if cid in blocked_parents:
            title = str(entry.get("title") or rec.get("title") or "")
            skipped.append((cid, title, blocked_parents[cid]))
            continue
        candidates.append({
            "id": cid,
            "title": str(entry.get("title") or rec.get("title") or ""),
            "status": rec["status"],
            "age_str": _format_age(int(age.total_seconds())),
            "brain_bytes": _dir_bytes(_brain_dir(cid)),
            "depth": rec.get("depth") or 0,
            "subagent_of": (rec.get("parent") or "") if (entry.get("via_parent") or rec.get("is_subagent")) else "",
        })

    def _print_skips():
        if skipped or too_young:
            print("\nskipped:")
            for scid, stitle, sreason in skipped:
                label = f" ({stitle[:40]})" if stitle else ""
                print(f"  {scid[:12]}{label} — {sreason}")
            if too_young:
                print(f"  {too_young} conversation(s) younger than {args.older_than}")

    if not candidates:
        print("no ledger conversations eligible for gc")
        _print_skips()
        return

    ordered, children_of = _sort_children_first(candidates, records)
    if not args.yes:
        print(f"{'ID':<14} {'AGE':<10} {'STATUS':<24} {'BRAIN':>9}  TITLE")
        for c in ordered:
            title_col = c["title"][:40]
            if c.get("subagent_of"):
                tag = f"subagent of {c['subagent_of'][:12]}"
                title_col = f"{title_col} ({tag})" if title_col else tag
            print(f"{c['id'][:12]:<14} {c['age_str']:<10} {c['status']:<24} "
                  f"{_human(c['brain_bytes']):>9}  {title_col}")
        _print_skips()
        total_brain = sum(c["brain_bytes"] for c in ordered)
        print(f"\ndry run: {len(ordered)} candidate(s), {_human(total_brain)} in brain/. "
              "Re-run with --yes to delete.")
        return

    deleted_ids = set()
    failed_ids = set()
    freed_bytes = 0
    for c in ordered:
        cid = c["id"]
        failed_child = next((ch for ch in children_of.get(cid, ()) if ch in failed_ids), None)
        if failed_child:
            _warn(f"skipping parent {cid}: child {failed_child} was not deleted")
            failed_ids.add(cid)
            continue
        ok_now, reval_reason = _revalidate_gc_candidate(d, cid)
        if not ok_now:
            _warn(f"skipping delete for {cid}: {reval_reason}")
            failed_ids.add(cid)
            continue
        bdir = _brain_dir(cid)
        plock = _presence_lock(cid)
        had_brain_before = bdir.exists() and not bdir.is_symlink()
        pre_brain_bytes = _dir_bytes(bdir)
        pre_lock_bytes = _dir_bytes(plock)
        del_data, del_kind, del_det = _rpc("DeleteCascadeTrajectory", {"cascadeId": cid}, d)
        if del_kind != "ok" or del_data is None:
            _warn(f"failed to delete {cid} ({del_kind}): {del_det}")
            failed_ids.add(cid)
            continue
        gone, reason = _confirm_trajectory_gone(
            d, cid, had_traj, had_search, timeout=getattr(args, "confirm_timeout", 20)
        )
        if not gone:
            _warn(f"refusing disk cleanup for {cid}: {reason}")
            failed_ids.add(cid)
            continue
        brain_left = bdir.exists() and not bdir.is_symlink()
        removed_by_app = had_brain_before and not brain_left
        leftover_brain_bytes = _dir_bytes(bdir) if brain_left else 0
        brain_freed = pre_brain_bytes if removed_by_app else 0
        leftover_lock_bytes = 0
        if plock.exists() or plock.is_symlink():
            leftover_lock_bytes = _dir_bytes(plock)
            plock.unlink()
        item_freed = brain_freed + max(pre_lock_bytes, leftover_lock_bytes)
        freed_bytes += item_freed
        _mark_ledger_deleted(cid)
        deleted_ids.add(cid)
        if brain_left:
            note = f" (leftover: {bdir}, {_human(leftover_brain_bytes)} — not deleted)"
        elif removed_by_app:
            note = " (removed by the app)"
        else:
            note = ""
        print(f"deleted {cid[:12]} ({c['title'] or 'untitled'}) — "
              f"freed {_human(item_freed)} ({item_freed} bytes){note}")

    print(f"\ndeleted {len(deleted_ids)} conversation(s), "
          f"freed {_human(freed_bytes)} ({freed_bytes} bytes)")
    if failed_ids:
        sys.exit(EXIT_ERR)


# --------------------------------------------------------------------------- quota
#
# The plan quota lives in an RPC the agentapi does not expose. The hub's UI reaches it
# over the daemon's TLS port with the session CSRF token — and MEASURED 2026-07-25, that
# token is the SAME string the daemon carries in its process args. So this needs no
# browser, no DevTools port and no WebSocket client: it is one urllib POST with the
# credential `discover()` already holds. (The Electron/CDP route works too — it was
# built and proven first — but it is ~150 lines of hand-rolled WebSocket and it only
# works when the app happens to have been launched with a debug port. Dropped: same
# answer, a tenth of the code, fewer preconditions.)


def _tls_ports(d: Daemon) -> list:
    """Candidate ports for the Connect/gRPC-Web endpoint, derived — never hardcoded.

    The daemon listens on TWO ports: one speaks native gRPC (discover() PROVED which,
    it is the one agentapi uses) and the OTHER serves the hub UI over TLS — that is
    where the Connect RPCs answer. Both numbers change on every boot. Empty when the
    pid is unknown (AGY_BRIDGE_PORT/TOKEN forced) or nothing else listens."""
    if not d.pid:
        return []
    return [p for p in _listen_ports(d.pid) if p != d.port]


def _quota_ports(d: Daemon) -> list:
    """_tls_ports(), but dying with an explanation when there are none."""
    if not d.pid:
        die("agy quota needs the live daemon pid to find its TLS port — unset "
            "AGY_BRIDGE_PORT/AGY_BRIDGE_TOKEN and retry.", EXIT_NO_DAEMON)
    ports = _tls_ports(d)
    if not ports:
        die(f"the daemon (pid {d.pid}) listens on no port besides gRPC — the quota "
            "endpoint is not up.\nOpen the Antigravity app (hub) and retry.", EXIT_NO_DAEMON)
    return ports


class RpcNotAllowed(ValueError):
    """Raised for any daemon method outside RPC_ALLOWLIST — before any I/O happens."""


def _check_allowed(method: str):
    # Exact membership, not a prefix or regex: "Get*" would also admit things like
    # GetTokenBase (a credential reader), and a typo must fail closed.
    if method not in RPC_ALLOWLIST:
        raise RpcNotAllowed(f"daemon RPC '{method}' is not in agy's allowlist")


def _connect_call(port: int, token: str, method: str, body=None):
    """One Connect-protocol call to LanguageServerService. Returns (data, kind, detail) —
    kind as in _classify(). The allowlist is enforced HERE too, so no code path in agy
    can reach a method outside it, not even by skipping _rpc().

    TLS verification is off BY NECESSITY and without loss: the daemon serves a
    self-signed cert for 127.0.0.1 that no trust store can validate. Nothing is weakened
    by it — the host is the literal loopback, the port came from the daemon's own pid via
    lsof, and the local threat model is unchanged (any local process already reads this
    token from `ps`; documented in SKILL.md).

    BOTH csrf headers are required: measured, `x-csrf-token` alone answers 401."""
    _check_allowed(method)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(
        f"https://127.0.0.1:{port}/{RPC_SERVICE}/{method}",
        data=json.dumps(body if body is not None else {}).encode(),
        headers={"content-type": "application/json", "connect-protocol-version": "1",
                 "x-csrf-token": token, "x-codeium-csrf-token": token})
    try:
        with urllib.request.urlopen(req, timeout=CALL_TIMEOUT, context=ctx) as r:
            reply = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        return None, ("auth" if e.code in (401, 403) else "app"), f"HTTP {e.code}: {detail}"
    except OSError as e:
        # Wrong sibling port answers here: TLS 'WRONG_VERSION_NUMBER' on the gRPC one.
        return None, "transport", str(getattr(e, "reason", e))[:200]
    try:
        return json.loads(reply), "ok", ""
    except (json.JSONDecodeError, ValueError):
        # A 200 that is not JSON is the daemon answering something else — an app-level
        # problem, not a dead port, and the exit code must say so.
        return None, "app", f"non-JSON reply: {reply[:150]}"


def _quota_rpc(port: int, token: str):
    """The plan-quota call, kept as its own name for cmd_quota's port-proving loop."""
    return _connect_call(port, token, "RetrieveUserQuotaSummary", {})


# The TLS port that answered last, per daemon pid. In-process only (one agy run polls
# the daemon many times in `new`/`gc`); nothing is written anywhere, so the module
# docstring's "no cache" rule across invocations still holds.
_RPC_PORT = {}


def _rpc(method: str, body=None, daemon: Daemon = None):
    """Generic daemon RPC: (data, kind, detail). Refuses — by raising RpcNotAllowed,
    before discovery or any socket — every method outside RPC_ALLOWLIST.

    Port probing is _quota_ports()'s: the sibling of the gRPC port that answers is the
    TLS one, proven by the reply. A reply's kind is returned as-is; only "transport"
    moves on to the next candidate port."""
    _check_allowed(method)
    d = daemon or discover()
    ports = _tls_ports(d)
    if not ports:
        # Not a die(): callers such as the pre-dispatch catalog check must be able to
        # warn and carry on when the daemon's TLS side is not reachable.
        return None, "transport", ("no TLS port: the daemon pid is unknown (AGY_BRIDGE_PORT/"
                                   "TOKEN forced) or it listens on nothing besides gRPC")
    known = _RPC_PORT.get(d.pid)
    if known in ports:
        ports = [known] + [p for p in ports if p != known]
    failures = []
    for port in ports:
        data, kind, detail = _connect_call(port, d.token, method, body)
        if kind != "transport":
            if kind == "ok":
                _RPC_PORT[d.pid] = port
            return data, kind, detail
        failures.append(f"127.0.0.1:{port}: {detail}")
    return None, "transport", "; ".join(failures) or "no TLS port answered"


def _unwrap(data):
    """Connect replies carry the payload either bare or under "response"."""
    if isinstance(data, dict) and isinstance(data.get("response"), dict):
        return data["response"]
    return data if isinstance(data, dict) else {}


# --------------------------------------------------------------------------- model catalog
#
# PROVEN 2026-11-13 (lead): `--model pro` and `--model flash` both ran
# gemini-3.8-flash-tiered, and unknown ids (claude-opus-5-5-max) silently fall back to
# the flash tier. agentapi never says so. The live catalog is the only way to refuse a
# bad id BEFORE spending quota, and the generator metadata the only way to see what ran.

TIERS = ("flash_lite", "flash", "pro")
# GetAvailableModels.tieredModelIds uses camelCase keys.
_TIER_KEYS = {"flashLite": "flash_lite", "flash_lite": "flash_lite", "flash": "flash", "pro": "pro"}


def _quota_bucket_group(mid: str, info: dict, groups: list):
    """Find the RetrieveUserQuotaSummary group for a model family, or None."""
    if not groups or info.get("disabled"):
        return None
    id_low = mid.lower()
    lbl_low = (info.get("label") or "").lower()
    prov = (info.get("provider") or "").upper()
    if "argon" in id_low or "argon" in lbl_low:
        for g in groups:
            name = (g.get("displayName") or "").lower()
            if "argon" in name or any("argon" in str(b.get("bucketId") or "").lower()
                                      for b in (g.get("buckets") or [])):
                return g
        return None
    if prov in ("ANTHROPIC", "OPENAI") or any(k in id_low or k in lbl_low for k in ("claude", "gpt")):
        for g in groups:
            text = f"{g.get('displayName') or ''} {g.get('description') or ''}".lower()
            if "claude" in text or "gpt" in text or any(
                    str(b.get("bucketId") or "").startswith("3p-") for b in (g.get("buckets") or [])):
                return g
        return None
    if prov == "GOOGLE" or "gemini" in id_low or "gemini" in lbl_low:
        for g in groups:
            name = (g.get("displayName") or "").lower()
            if "gemini" in name and "argon" not in name:
                return g
    return None


def _is_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _interpret_bucket(b: dict) -> dict:
    """Interpret a quota bucket (or quotaInfo dict) under the repo's zero-omission rule.

    Protobuf JSON omits zero values, so a missing or non-numeric remainingFraction
    means 0.0 (exhausted), never 'unknown'."""
    raw = b.get("remainingFraction")
    frac = float(raw) if _is_num(raw) else 0.0
    if frac < 0:
        frac = 0.0
    reset = str(b.get("resetTime") or "")
    return {
        "fraction": frac,
        "exhausted": frac <= 0,
        "reset": reset,
        "eta": _eta(reset),
    }


def _quota_from_group(group: dict, model_quota=None, *, inferred: bool = True):
    """Build a model's quota dict from its RetrieveUserQuotaSummary group.

    Every bucket is interpreted through _interpret_bucket so a missing
    remainingFraction means 0 (exhausted), matching `agy quota`."""
    buckets = [b for b in (group.get("buckets") or []) if isinstance(b, dict)]
    if not buckets:
        return model_quota
    interpreted = [(b, _interpret_bucket(b)) for b in buckets]
    primary_b, primary_info = min(interpreted, key=lambda pair: (
        pair[1]["fraction"],
        0 if str(pair[0].get("window") or "") == "5h" else 1,
    ))
    p_pct = round(primary_info["fraction"] * 100)
    extras = []
    for b, b_info in interpreted:
        if b is primary_b:
            continue
        b_pct = round(b_info["fraction"] * 100)
        if b_pct != p_pct:
            win = str(b.get("window") or b.get("bucketId") or "other")
            extras.append(f"{win} {b_pct:.0f}%")
    out = {
        "remainingFraction": primary_info["fraction"],
        "resetTime": primary_info["reset"],
    }
    if inferred:
        out["_inferred"] = True
    if extras:
        out["_extra"] = ", ".join(extras)
    return out


def _catalog(daemon: Daemon = None):
    """The live model catalog, or (None, reason) when it cannot be read.

    Returns ({"models": {id: info}, "tiers": {tier: id}, "default": id}, "") where info
    holds label, enum, provider, disabled, picker (shown in the app's model picker) and
    quota ({remainingFraction, resetTime} when the daemon gives it)."""
    avail, kind, detail = _rpc("GetAvailableModels", {}, daemon)
    config, _ckind, _cdetail = _rpc("GetCascadeModelConfigData", {}, daemon)
    if avail is None and config is None:
        return None, f"{kind}: {detail}"
    quota_data, _qkind, _qdetail = _rpc("RetrieveUserQuotaSummary", {}, daemon)
    quota_groups = _unwrap(quota_data).get("groups") or []
    if not isinstance(quota_groups, list):
        quota_groups = []
    models, tiers, default = {}, {}, ""
    a = _unwrap(avail)
    raw_models = a.get("models") or {}
    if isinstance(raw_models, list):  # tolerate a list shape as well as the map
        raw_models = {str(m.get("modelId") or m.get("id") or ""): m for m in raw_models
                      if isinstance(m, dict)}
    for mid, m in raw_models.items():
        if not mid or not isinstance(m, dict):
            continue
        models[mid] = {"label": str(m.get("displayName") or m.get("label") or ""),
                       "enum": str(m.get("model") or ""),
                       "provider": str(m.get("modelProvider") or "").replace("MODEL_PROVIDER_", ""),
                       "disabled": bool(m.get("disabled")), "picker": False, "quota": None}
    for k, v in (a.get("tieredModelIds") or {}).items():
        if k in _TIER_KEYS and isinstance(v, str) and v:
            tiers[_TIER_KEYS[k]] = v
    default = str(a.get("defaultAgentModelId") or "")
    for c in _picker_entries(_unwrap(config)):
        mid = c["modelId"]
        info = models.setdefault(mid, {"label": "", "enum": "", "provider": "",
                                       "disabled": False, "picker": False, "quota": None})
        info["picker"] = True
        info["label"] = c["label"] or info["label"]
        info["disabled"] = info["disabled"] or c["disabled"]
        if c["quota"] is not None:
            info["quota"] = c["quota"]
    if quota_groups:
        for mid, info in models.items():
            grp = _quota_bucket_group(mid, info, quota_groups)
            if grp is not None:
                info["quota"] = _quota_from_group(grp, info["quota"])
    if not models:
        return None, "the catalog reply carried no models"
    return {"models": models, "tiers": tiers, "default": default}, ""


def _picker_entries(config: dict) -> list:
    """Model rows of GetCascadeModelConfigData, wherever they sit in the reply: every
    dict carrying a string `modelId` and a `label`."""
    out, seen = [], set()

    def walk(o):
        if isinstance(o, dict):
            mid = o.get("modelId")
            if isinstance(mid, str) and mid and "label" in o and mid not in seen:
                seen.add(mid)
                q = o.get("quotaInfo")
                out.append({"modelId": mid, "label": str(o.get("label") or ""),
                            "disabled": bool(o.get("disabled")),
                            "quota": q if isinstance(q, dict) else None})
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(config)
    return out


def _quota_phrase(q) -> str:
    if not isinstance(q, dict) or not q:
        return "-"
    info = _interpret_bucket(q)
    frac = info["fraction"]
    eta = info["eta"]
    reset = f"resets {'in ' + eta if eta not in ('now', '-') else eta}"
    phrase = f"{frac * 100:.0f}% left, {reset}"
    if q.get("_extra"):
        phrase += f" ({q['_extra']})"
    if q.get("_inferred"):
        phrase = "~" + phrase
    return phrase


def _cmd_models_catalog(args):
    d = discover()
    if args.raw:
        for method in ("GetAvailableModels", "GetCascadeModelConfigData", "RetrieveUserQuotaSummary"):
            data, kind, detail = _rpc(method, {}, d)
            print(f"== {method} ==")
            print(json.dumps(data, indent=2, ensure_ascii=False) if data is not None
                  else f"  failed ({kind}): {detail}")
        return
    cat, why = _catalog(d)
    if cat is None:
        die(f"could not read the live model catalog from the daemon: {why}\n"
            "(the old Gemini API listing is still at: agy models --api)", EXIT_NO_DAEMON)
    as_json = bool(getattr(args, "json", False))
    needle = (args.filter or "").lower()
    rows = sorted(cat["models"].items(), key=lambda kv: (not kv[1]["picker"], kv[0]))
    if as_json:
        models_out = []
        hidden = 0
        for mid, m in rows:
            if needle and needle not in mid.lower() and needle not in m["label"].lower():
                continue
            if not m["picker"] and not args.all:
                hidden += 1
                continue
            models_out.append({
                "id": mid,
                "label": m["label"],
                "enum": m["enum"],
                "provider": m["provider"],
                "disabled": m["disabled"],
                "picker": m["picker"],
                "default": mid == cat["default"],
                "quota": m["quota"],
            })
        print(json.dumps({
            "models": models_out,
            "tiers": cat["tiers"],
            "default": cat["default"],
            "hidden": hidden,
        }, indent=2, ensure_ascii=False))
        return
    print(f"{'--model ID':<34} {'LABEL':<32} QUOTA")
    hidden = 0
    any_inferred = False
    for mid, m in rows:
        if needle and needle not in mid.lower() and needle not in m["label"].lower():
            continue
        if not m["picker"] and not args.all:
            hidden += 1
            continue
        if isinstance(m["quota"], dict) and m["quota"].get("_inferred"):
            any_inferred = True
        flags = " (DISABLED)" if m["disabled"] else ""
        flags += " (default)" if mid == cat["default"] else ""
        print(f"{mid:<34} {(m['label'] or '-')[:32]:<32} {_quota_phrase(m['quota'])}{flags}")
    if any_inferred:
        print("\n~ quota inferred from family bucket name heuristics")
    if cat["tiers"]:
        prefix = "" if any_inferred else "\n"
        print(f"{prefix}tiers (resolved server-side; prefer an exact id): " + ", ".join(
            f"{t} -> {cat['tiers'][t]}" for t in TIERS if t in cat["tiers"]))
    if hidden:
        print(f"{hidden} more catalog ids outside the agent picker: agy models --all")


def cmd_models(args):
    if args.api:
        return _cmd_models_api(args)
    return _cmd_models_catalog(args)


def _warn(msg: str):
    print(f"agy: {msg}", file=sys.stderr)


def _check_model(model: str, allow_fallback: bool, daemon: Daemon):
    """Pre-dispatch gate for `new --model`. Returns (catalog or None, expected id or None).

    expected is what the generator metadata should report afterwards: the id itself, the
    id a tier resolves to, or None when a tier cannot be resolved (nothing to compare).
    Refuses unknown/disabled ids and unreadable catalogs (exit 1) unless allow_fallback."""
    cat, why = _catalog(daemon)
    if model in TIERS:
        resolved = (cat or {}).get("tiers", {}).get(model)
        if resolved:
            label = cat["models"].get(resolved, {}).get("label")
            _warn(f"warning: --model {model} is a TIER, not a model: it runs {resolved}"
                  f"{f' ({label})' if label else ''} right now. Pin an exact id to choose "
                  "the model (see: agy models).")
        else:
            _warn(f"warning: --model {model}: tier, resolves server-side; usually flash. "
                  "Pin an exact id to choose the model (see: agy models).")
        return cat, resolved
    if cat is None:
        if allow_fallback:
            _warn(f"WARNING: could not read the live model catalog ({why}); "
                  f"--allow-fallback: dispatching '{model}' UNCHECKED — the app silently "
                  "runs the flash tier for an unknown id.")
            return None, model
        die(f"could not read the live model catalog ({why}); refusing to dispatch '{model}' "
            "unchecked.\n  Pass --allow-fallback to dispatch anyway.", EXIT_ERR)
    info = cat["models"].get(model)
    if info and not info["disabled"]:
        return cat, model
    reason = "is DISABLED in the live catalog" if info else "is not in the live catalog"
    if allow_fallback:
        _warn(f"WARNING: --model '{model}' {reason}; --allow-fallback: dispatching anyway. "
              "The app will most likely run the flash tier instead.")
        return cat, model
    near = difflib.get_close_matches(model, [m for m, i in cat["models"].items()
                                             if not i["disabled"]], n=3, cutoff=0.6)
    die(f"--model '{model}' {reason}: the app would silently run the flash tier instead.\n"
        + (f"  did you mean: {', '.join(near)}\n" if near else "")
        + "  See the exact ids with `agy models`, or pass --allow-fallback to dispatch anyway.",
        EXIT_ERR)


def _ran_models(data) -> list:
    """(responseModel, modelDisplayName) per generator call, in order, from
    GetCascadeTrajectoryGeneratorMetadata. Only the model fields are read: the same
    reply carries the agent's full system prompt, which agy never prints."""
    out = []
    gens = _unwrap(data).get("generatorMetadata")
    if not isinstance(gens, list):
        gens = []
    for g in gens:
        cm = g.get("chatModel") if isinstance(g, dict) else None
        if isinstance(cm, dict) and cm.get("responseModel"):
            out.append((str(cm["responseModel"]), str(cm.get("modelDisplayName") or "")))
    return out


def _generator_models(daemon: Daemon, conv: str):
    """(list of ran models, error detail) — error is "" when the RPC answered."""
    data, kind, detail = _rpc("GetCascadeTrajectoryGeneratorMetadata", {"cascadeId": conv}, daemon)
    if data is None:
        return [], f"{kind}: {detail}"
    return _ran_models(data), ""


def _await_ran_model(daemon: Daemon, conv: str, timeout: float, skip=0):
    """Poll until generator call number `skip` (0-based) reports a responseModel, for at
    most `timeout` seconds. Returns ((responseModel, modelDisplayName), error_detail)."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    last_err = ""
    while True:
        ran, err = _generator_models(daemon, conv)
        if len(ran) > skip:
            return ran[skip], ""
        last_err = err
        if err.startswith(("app:", "auth:")):
            return None, err
        left = deadline - time.monotonic()
        if left <= 0:
            return None, last_err
        time.sleep(min(2.0, left))


def _model_matches(expected: str, ran, cat) -> bool:
    """responseModel equals the id, or its display name equals the catalog label. The
    label rule is needed: a proven gemini-4-argon-high pin reports responseModel
    gemini-4-argon-trial with modelDisplayName "Gemini 4 Argon (High)"."""
    response_model, display = ran
    if response_model == expected:
        return True
    label = ((cat or {}).get("models", {}).get(expected) or {}).get("label") or ""
    return bool(label and display and label.strip().lower() == display.strip().lower())


def _report_ran(requested: str, expected, ran, cat) -> int:
    """Print what ran; return EXIT_OK or EXIT_MODEL_MISMATCH."""
    response_model, display = ran
    _warn(f"ran: {display or '?'} ({response_model})")
    if expected is None:
        _warn(f"(requested tier '{requested}' could not be resolved, so there is nothing to compare)")
        return EXIT_OK
    if _model_matches(expected, ran, cat):
        return EXIT_OK
    want = requested if requested == expected else f"{requested} -> {expected}"
    bar = "!" * 72
    print(f"{bar}\nagy: MODEL MISMATCH: requested {want}, but the agent ran "
          f"{display or '?'} ({response_model}).\nagy: the app fell back silently. Do not "
          f"label this run as {requested}; stop it in the app if the model matters.\n{bar}",
          file=sys.stderr)
    return EXIT_MODEL_MISMATCH


def _eta(iso: str) -> str:
    """'resets in' from an ISO-8601 UTC instant — the absolute time alone does not answer
    the only question the owner has ("can I dispatch now or not?")."""
    if not iso:
        return "-"
    try:
        when = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return "-"
    secs = int((when - datetime.now(timezone.utc)).total_seconds())
    if secs <= 0:
        return "now"
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    if days:
        return f"{days}d {hours}h"
    return f"{hours}h {rem // 60}m" if hours else f"{rem // 60}m"


def _bar(frac: float, width=10) -> str:
    """A bucket with anything left NEVER renders as an empty bar: an empty bar must mean
    EXHAUSTED and nothing else, so rounding is not allowed to lie about that."""
    filled = 0 if frac <= 0 else max(1, min(width, int(round(frac * width))))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def cmd_quota(args):
    d = discover()
    data, kind, failures = None, "transport", []
    # Which sibling port serves TLS is PROVEN by the answer, exactly like discover()
    # proves the gRPC port — no guessing from the port number.
    for port in _quota_ports(d):
        data, kind, detail = _quota_rpc(port, d.token)
        if data is not None:
            break
        failures.append(f"127.0.0.1:{port}: {detail}")
    if data is None:
        die("could not read the quota from the daemon:\n  " + "\n  ".join(failures) +
            "\nAn app update may have renamed the RPC (" + QUOTA_RPC.split("/")[-1] + ").",
            _exit_code_for(kind))
    if args.raw:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return
    groups = (data.get("response") or data).get("groups") or []
    if not groups:
        die("quota reply carries no groups: {}".format(json.dumps(data)[:200]), EXIT_ERR)
    print("== plan quota (live from the Antigravity session) ==")
    for g in groups:
        models = str(g.get("description") or "")
        models = models.split(":", 1)[1].strip() if models.startswith("Models within") else models
        print("\n{}{}".format(g.get("displayName") or "?", f" — {models}" if models else ""))
        for b in g.get("buckets") or []:
            info = _interpret_bucket(b)
            frac = info["fraction"]
            reset = info["reset"]
            when = f"({reset[:16].replace('T', ' ')}Z)" if reset else ""
            eta = info["eta"]
            phrase = {"now": "resets now", "-": "reset time unknown"}.get(eta, f"resets in {eta}")
            print("  {} {:<16} {:>6}  {}  {:<27} {}".format(
                "!" if info["exhausted"] else " ",
                b.get("displayName") or b.get("bucketId") or "?",
                f"{frac * 100:.1f}%", _bar(frac),
                ("EXHAUSTED, " + phrase) if info["exhausted"] else phrase, when))
            # Only for a spent bucket: there the server's own sentence carries what our
            # arithmetic cannot (credits, which limit actually blocks you).
            if info["exhausted"] and b.get("description"):
                print(textwrap.fill(" ".join(str(b["description"]).split()), width=78,
                                    initial_indent="      ", subsequent_indent="      "))


# --------------------------------------------------------------------------- gemini api

def _api_account() -> str:
    if API_ACCOUNT != _INIT_API_ACCOUNT:
        return API_ACCOUNT
    return os.environ.get("AGY_API_KEY_ACCOUNT") or getpass.getuser()


def _windows_credential(account: str) -> str:
    """Windows Credential Manager via the optional keyring package (service, account)."""
    try:
        import keyring
    except ImportError:
        return ""
    for service in API_KEY_SERVICES:
        try:
            k = keyring.get_password(service, account) or ""
        except Exception:
            k = ""
        if k.strip():
            return k.strip()
    return ""


def _api_key(required=True) -> str:
    """Env override first (explicit intent beats stored state), then the Keychain.
    Read fresh per run and never returned to any output path — same discipline the
    CSRF token gets above."""
    env = os.environ.get("GEMINI_API_KEY", "").strip()
    if env:
        return env
    if IS_WINDOWS:
        k = _windows_credential(_api_account())
        if k or not required:
            return k
        die("gemini api key not found: set GEMINI_API_KEY or store it in Windows Credential "
            f"Manager (keyring {API_KEY_SERVICES[0]}/{_api_account()})", EXIT_AUTH)
    account = _api_account()
    for service in API_KEY_SERVICES:
        for cmd in (
            ["security", "find-generic-password", "-s", service, "-a", account, "-w"],
            ["security", "find-generic-password", "-s", service, "-w"],
        ):
            try:
                r = _run(cmd)
            except (OSError, subprocess.SubprocessError):
                continue
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
    if required:
        die(f"gemini api key not found in Keychain ({API_KEY_SERVICES[0]}/{account})", EXIT_AUTH)
    return ""


def _api_key_present() -> bool:
    """Attribute-only Keychain presence check (never passes `-w` and never prompts to unlock)."""
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return True
    if IS_WINDOWS:
        k = _windows_credential(_api_account())
        return bool(k)
    account = _api_account()
    for service in API_KEY_SERVICES:
        for cmd in (
            ["security", "find-generic-password", "-s", service, "-a", account],
            ["security", "find-generic-password", "-s", service],
        ):
            try:
                r = _run(cmd)
            except (OSError, subprocess.SubprocessError):
                continue
            if r.returncode == 0:
                return True
    return False


def _die_http(e, what: str):
    """Short and key-free — the message comes from the reply body, which never carries
    the credential because the credential never left the header.

    A credential problem must be distinguishable from a bad request, and the status
    code alone does not do it: measured live, an invalid key answers **400
    INVALID_ARGUMENT** (not 401/403) and only the google.rpc.ErrorInfo `reason` says
    API_KEY_INVALID. So both signals map to EXIT_AUTH."""
    msg, body = "", {}
    try:
        body = json.loads(e.read().decode("utf-8", "replace"))
        if isinstance(body, dict):
            msg = str(body.get("error", {}).get("message", ""))[:300]
    except (OSError, ValueError):
        body = {}
    key_problem = any(r.startswith("API_KEY") for r in _find(body, "reason"))
    die(f"gemini api HTTP {e.code} on {what}: {msg or e.reason}",
        EXIT_AUTH if e.code in (401, 403) or key_problem else EXIT_ERR)


def _api_open(path: str, payload=None, timeout=None):
    """One call to the Gemini API; the caller closes the response.

    The key goes in the x-goog-api-key HEADER and never in the query string: a URL
    ends up in proxy logs, shell history and error text, a header does not."""
    what = path.split("?")[0]
    req = urllib.request.Request(
        f"{API_BASE}/{path}",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"x-goog-api-key": _api_key(), "content-type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout or API_TIMEOUT)
    except urllib.error.HTTPError as e:
        _die_http(e, what)
    except OSError as e:
        die(f"gemini api unreachable on {what}: {getattr(e, 'reason', e)}", EXIT_ERR)


def _api_json(path: str, payload=None, timeout=None) -> dict:
    with _api_open(path, payload, timeout) as r:
        try:
            return json.loads(r.read().decode("utf-8", "replace"))
        except (json.JSONDecodeError, ValueError):
            die(f"gemini api returned non-JSON on {path.split('?')[0]}", EXIT_ERR)


def _stdin_or(value) -> str:
    """Missing or '-' means stdin, so `cat file | agy ask -` composes like any unix tool.
    An ABSENT prompt on a terminal is a mistake, not a request to type one: say so
    instead of hanging on a read nobody expected. Explicit '-' still means "I'll type it"."""
    if value and value != "-":
        return value
    if value is None and sys.stdin.isatty():
        die("no prompt: pass it as an argument, pipe it in, or use '-' to type it")
    text = sys.stdin.read().strip()
    if not text:
        die("empty prompt (pass it as an argument or pipe it on stdin)")
    return text


def _load_schema(src: str) -> dict:
    try:
        raw = sys.stdin.read() if src == "-" else Path(src).expanduser().read_text()
        return json.loads(raw)
    except OSError as e:
        die(f"--json schema unreadable: {e}")
    except (json.JSONDecodeError, ValueError) as e:
        die(f"--json schema is not valid JSON: {e}")


def _human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


def _upload_part(spec: str) -> dict:
    """Upload one file to the Files API and return the `fileData` part that references it.

    The file is stored by Google for 48h (said in --help: it changes the decision for a
    sensitive document). The key travels in the same x-goog-api-key header as everything
    else here — never in the URL."""
    p = Path(spec).expanduser()
    if not p.is_file():
        die(f"--file not found: {p}" if not p.exists() else f"--file is not a file: {p}")
    try:
        data = p.read_bytes()
    except OSError as e:
        die(f"--file unreadable: {e}")
    mime = mimetypes.guess_type(p.name)[0]
    if not mime:
        mime = "application/octet-stream"
        print(f"agy: unknown type for {p.name} — sending as {mime}; the model may refuse it",
              file=sys.stderr)
    req = urllib.request.Request(UPLOAD_URL, data=data, headers={
        "x-goog-api-key": _api_key(),
        "X-Goog-Upload-Protocol": "raw",
        # Headers are latin-1 on the wire: a non-ASCII filename would raise here instead
        # of uploading. The display name is cosmetic, so we degrade it rather than fail.
        "X-Goog-Upload-Display-Name": p.name.encode("ascii", "replace").decode(),
        "Content-Type": mime})
    try:
        with urllib.request.urlopen(req, timeout=API_TIMEOUT) as r:
            reply = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        _die_http(e, f"file upload ({p.name})")
    except (OSError, ValueError) as e:
        die(f"file upload failed for {p.name}: {getattr(e, 'reason', e)}", EXIT_ERR)
    f = reply.get("file") or reply
    # Big media (video, long audio) lands as PROCESSING and is REFUSED by generateContent
    # until it turns ACTIVE — polling here is what makes `--file clip.mp4` work at all.
    deadline = time.time() + FILE_WAIT
    while str(f.get("state") or "ACTIVE") == "PROCESSING":
        name = str(f.get("name") or "")
        if not name:
            die(f"{p.name} is PROCESSING but the reply carries no name to poll: "
                f"{json.dumps(f)[:200]}", EXIT_ERR)
        if time.time() > deadline:
            die(f"{p.name} still PROCESSING after {FILE_WAIT}s (raise AGY_FILE_WAIT)", EXIT_ERR)
        time.sleep(2)
        got = _api_json(name, timeout=30)
        f = got.get("file") or got
    state = str(f.get("state") or "ACTIVE")
    if state != "ACTIVE":
        err = (f.get("error") or {}).get("message") or json.dumps(f.get("error") or {})[:200]
        die(f"{p.name} is {state} on the server: {err}", EXIT_ERR)
    uri = str(f.get("uri") or "")
    if not uri:
        die(f"the Files API returned no uri for {p.name}: {json.dumps(f)[:200]}", EXIT_ERR)
    print("agy: sent {} ({}, {}) as {}".format(
        p.name, f.get("mimeType") or mime, _human(len(data)), f.get("name") or uri),
        file=sys.stderr)
    return {"fileData": {"fileUri": uri, "mimeType": str(f.get("mimeType") or mime)}}


def _render_parts(parts: list) -> str:
    """Text plus code-execution parts, rendered readable: dropping executableCode and
    codeExecutionResult would hide the actual work `--exec` paid for. Parts carrying
    only a thoughtSignature (empty text) are not output and are skipped."""
    out = []
    for p in parts:
        if p.get("thought"):
            continue
        if p.get("text"):
            out.append(p["text"])
        code = p.get("executableCode") or {}
        if code.get("code"):
            out.append("\n```{}\n{}\n```\n".format(
                str(code.get("language", "")).lower(), code["code"].strip()))
        res = p.get("codeExecutionResult") or {}
        if res:
            out.append("[{}]\n{}\n".format(res.get("outcome", "?"), res.get("output", "")))
    return "".join(out)


def _warn_grounding(cand: dict):
    q = (cand.get("groundingMetadata") or {}).get("webSearchQueries") or []
    if q:
        print("agy: grounded on: " + " | ".join(str(x) for x in q), file=sys.stderr)


def _warn_finish(cand: dict, usage: dict):
    """Anything the caller must KNOW goes to stderr so stdout stays pipe-clean. An
    answer cut short by the token cap looks exactly like a short answer — say so."""
    fin = str(cand.get("finishReason") or "")
    if not fin or fin == "STOP":
        return
    extra = ""
    if fin == "MAX_TOKENS":
        extra = (" — {} thinking + {} answer tokens hit the cap; raise --max-tokens".format(
            usage.get("thoughtsTokenCount", 0), usage.get("candidatesTokenCount", 0)))
    print(f"agy: incomplete answer (finishReason={fin}){extra}", file=sys.stderr)


def _first_candidate(reply: dict) -> dict:
    cands = reply.get("candidates") or []
    if not cands:
        fb = reply.get("promptFeedback") or {}
        die("gemini returned no candidates (blockReason={})".format(fb.get("blockReason", "none")),
            EXIT_ERR)
    return cands[0]


def _ext_for(mime: str) -> str:
    """The extension follows the mimeType the API ACTUALLY returned: a .jpg holding
    PNG bytes is a lie the next tool in the pipe pays for."""
    sub = mime.split("/")[-1].split(";")[0].strip().lower()
    return "." + {"jpeg": "jpg", "mpeg": "mp3", "quicktime": "mov", "x-wav": "wav"}.get(sub, sub)


def _write_blob(out: str, blob: dict) -> str:
    p = Path(out).expanduser()
    ext = _ext_for(str(blob.get("mimeType", "")))
    if len(ext) > 1 and p.suffix.lower() != ext:
        print(f"agy: saving as {ext} — the API returned {blob.get('mimeType')}", file=sys.stderr)
        p = p.with_suffix(ext)
    try:
        data = base64.b64decode(blob.get("data") or "")
    except ValueError as e:
        die(f"gemini returned undecodable base64: {e}", EXIT_ERR)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)


def _write_wav(out: str, mime: str, pcm: bytes) -> str:
    """`audio/l16` is RAW 16-bit little-endian PCM, NOT a WAV: writing those bytes into
    a .wav produces a file no player opens. Rate and channels are parsed from the reply
    instead of hardcoded — the model is free to change them under us."""
    channels, rate = 1, 24000
    for field in mime.split(";")[1:]:
        k, _, v = field.partition("=")
        k, v = k.strip().lower(), v.strip()
        if not v.isdigit():
            continue
        if k == "rate":
            rate = int(v)
        elif k == "channels":
            channels = int(v)
    p = Path(out).expanduser().with_suffix(".wav")
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return str(p)


def _inline_blob(parts: list) -> dict:
    return next((p["inlineData"] for p in parts if p.get("inlineData")), {})


def cmd_ask(args):
    # Prompt FIRST: a missing prompt must fail before any byte is uploaded. Attachments
    # come BEFORE the text in `parts` — the documented order for multimodal prompts.
    prompt = _stdin_or(args.prompt)
    parts = [_upload_part(f) for f in (args.file or [])] + [{"text": prompt}]
    body = {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"maxOutputTokens": args.max_tokens}}
    if args.json:
        body["generationConfig"]["responseMimeType"] = "application/json"
        body["generationConfig"]["responseSchema"] = _load_schema(args.json)
    if args.system:
        body["systemInstruction"] = {"parts": [{"text": args.system}]}
    tools = ([{"googleSearch": {}}] if args.search else []) \
        + ([{"codeExecution": {}}] if args.exec else []) \
        + ([{"urlContext": {}}] if args.url else [])
    if tools:
        body["tools"] = tools
    if args.stream:
        return _ask_stream(args, body)

    reply = _api_json(f"models/{args.model}:generateContent", body)
    if args.raw:
        print(json.dumps(reply, indent=2, ensure_ascii=False))
        return
    cand = _first_candidate(reply)
    text = _render_parts((cand.get("content") or {}).get("parts") or [])
    _warn_grounding(cand)
    _warn_finish(cand, reply.get("usageMetadata") or {})
    if not text.strip():
        # A caller trusting the exit code must never read an empty stdout as a success.
        die("gemini returned an empty answer", EXIT_ERR)
    print(text.rstrip())


def _ask_stream(args, body):
    """Print each chunk as it lands — consuming the whole body first would defeat the
    only reason to stream. Parts with empty text (thoughtSignature carriers) yield
    nothing, so the stream stays silent until real output starts."""
    printed, cand, usage = False, {}, {}
    with _api_open(f"models/{args.model}:streamGenerateContent?alt=sse", body) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                chunk = json.loads(line[5:].strip())
            except (json.JSONDecodeError, ValueError):
                continue
            if args.raw:
                print(json.dumps(chunk, ensure_ascii=False), flush=True)
                printed = True
                continue
            usage = chunk.get("usageMetadata") or usage
            for c in chunk.get("candidates") or []:
                cand = c
                text = _render_parts((c.get("content") or {}).get("parts") or [])
                if text:
                    print(text, end="", flush=True)
                    printed = True
    if printed and not args.raw:
        print()
    _warn_grounding(cand)
    _warn_finish(cand, usage)
    if not printed:
        die("gemini streamed no output", EXIT_ERR)


def cmd_img(args):
    reply = _api_json(f"models/{args.model}:generateContent", {
        "contents": [{"role": "user", "parts": [{"text": _stdin_or(args.prompt)}]}],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}})
    parts = (_first_candidate(reply).get("content") or {}).get("parts") or []
    blob = _inline_blob(parts)
    note = _render_parts(parts).strip()
    if not blob:
        die("gemini returned no image" + (f": {note[:200]}" if note else ""), EXIT_ERR)
    if note:
        print(f"agy: {note[:200]}", file=sys.stderr)
    print(_write_blob(args.out, blob))


def cmd_tts(args):
    reply = _api_json(f"models/{args.model}:generateContent", {
        "contents": [{"role": "user", "parts": [{"text": _stdin_or(args.text)}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": args.voice}}}}})
    blob = _inline_blob((_first_candidate(reply).get("content") or {}).get("parts") or [])
    if not blob:
        die("gemini returned no audio", EXIT_ERR)
    mime = str(blob.get("mimeType", ""))
    if "l16" in mime or "pcm" in mime:
        try:
            pcm = base64.b64decode(blob.get("data") or "")
        except ValueError as e:
            die(f"gemini returned undecodable base64: {e}", EXIT_ERR)
        print(_write_wav(args.out, mime, pcm))
    else:
        # Already a container (the API may switch formats) — write it as-is.
        print(_write_blob(args.out, blob))


def cmd_embed(args):
    model = args.model
    reply = _api_json(f"models/{model}:embedContent",
                      {"model": f"models/{model}", "content": {"parts": [{"text": _stdin_or(args.text)}]}})
    if args.json:
        print(json.dumps(reply, indent=2, ensure_ascii=False))
        return
    values = (reply.get("embedding") or {}).get("values") or []
    if not values:
        die("gemini returned no embedding", EXIT_ERR)
    print(f"agy: {len(values)} dims ({model})", file=sys.stderr)
    print(json.dumps(values))


def _cmd_models_api(args):
    """The Gemini API's own model list (lane 2), kept under `agy models --api`."""
    rows = _api_json("models?pageSize=200").get("models") or []
    needle = (args.filter or "").lower()
    as_json = bool(getattr(args, "json", False))
    if as_json:
        out = []
        for m in rows:
            name = str(m.get("name", "")).split("/")[-1]
            if needle and needle not in name.lower() and needle not in str(m.get("displayName", "")).lower():
                continue
            out.append({
                "model": name,
                "displayName": m.get("displayName"),
                "inputTokenLimit": m.get("inputTokenLimit"),
                "outputTokenLimit": m.get("outputTokenLimit"),
                "supportedGenerationMethods": m.get("supportedGenerationMethods") or [],
            })
        print(json.dumps({"models": out}, indent=2, ensure_ascii=False))
        return
    print(f"{'MODEL':<38} {'IN':>9} {'OUT':>7}  METHODS")
    for m in rows:
        name = str(m.get("name", "")).split("/")[-1]
        if needle and needle not in name.lower() and needle not in str(m.get("displayName", "")).lower():
            continue
        print("{:<38} {:>9} {:>7}  {}".format(
            name, m.get("inputTokenLimit", "?"), m.get("outputTokenLimit", "?"),
            ",".join(m.get("supportedGenerationMethods") or [])))


def _download(out: str, uri: str) -> str:
    """Veo file URIs are key-protected too: same header, still never ?key=."""
    p = Path(out).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(uri, headers={"x-goog-api-key": _api_key()})
    try:
        with urllib.request.urlopen(req, timeout=API_TIMEOUT) as r, open(p, "wb") as f:
            while True:
                buf = r.read(1 << 16)
                if not buf:
                    break
                f.write(buf)
    except urllib.error.HTTPError as e:
        _die_http(e, "video download")
    except OSError as e:
        die(f"video download failed: {e}", EXIT_ERR)
    return str(p)


def _save_video(out: str, op: dict) -> str:
    """NOT PROVEN E2E — generating a clip bills the owner, so this path is written to
    the documented contract, not to an observed reply. Both shapes the contract allows
    are accepted (inline base64 or a file URI); anything else prints the raw operation
    instead of guessing, so the failure is legible rather than silent."""
    for key in ("bytesBase64Encoded", "videoBytes"):
        for data in _find(op, key):
            return _write_blob(out, {"mimeType": "video/mp4", "data": data})
    for uri in _find(op, "uri"):
        if uri.startswith("http"):
            return _download(out, uri)
    die("veo finished but no video was found in the reply (shape not proven e2e):\n"
        + json.dumps(op, indent=2)[:800], EXIT_ERR)


def cmd_video(args):
    op = args.op
    if not op:
        _require_yes(args, "agy video", why="bills real money per clip (Veo, paid tier)")
        reply = _api_json(f"models/{args.model}:predictLongRunning",
                          {"instances": [{"prompt": _stdin_or(args.prompt)}],
                           "parameters": {"sampleCount": 1}})
        op = str(reply.get("name") or "")
        if not op:
            die(f"veo returned no operation name: {json.dumps(reply)[:200]}", EXIT_ERR)
    if not args.wait:
        print(op)
        print(f"agy: still rendering — poll it with:  agy video --op {op} --wait -o {args.out}",
              file=sys.stderr)
        return
    deadline = time.time() + VIDEO_WAIT
    while True:
        status = _api_json(op, timeout=30)
        if status.get("done"):
            break
        if time.time() > deadline:
            die(f"veo still running after {VIDEO_WAIT}s — resume with: agy video --op {op} --wait",
                EXIT_ERR)
        time.sleep(10)
    if status.get("error"):
        die("veo failed: " + json.dumps(status["error"])[:300], EXIT_ERR)
    print(_save_video(args.out, status))


# --------------------------------------------------------------------------- doctor

DOCTOR_LEVELS = ("OK", "INFO", "WARN", "FAIL", "SKIP")


def _doctor_check(section: str, name: str, level: str, detail: str, fix: str = "") -> dict:
    return {"section": section, "name": name, "level": level, "detail": detail, "fix": fix}


def _doctor_summary(checks: list) -> dict:
    counts = {lvl: 0 for lvl in DOCTOR_LEVELS}
    for c in checks:
        lvl = c.get("level")
        if lvl in counts:
            counts[lvl] += 1
    counts["exit"] = 1 if counts["FAIL"] > 0 else 0
    return counts


def _agy_git_rev() -> str:
    script_path = Path(__file__).resolve()
    # Only trust git when agy sits at the root of its own checkout: a Homebrew install lives
    # inside /opt/homebrew, which is itself a git repo with an unrelated HEAD.
    if not (script_path.parent / ".git").exists():
        return f"v{__version__}"
    try:
        r = _run(["git", "-C", str(script_path.parent), "rev-parse", "--short", "HEAD"], timeout=3)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    # Installed from a release (Homebrew, tarball): no git checkout, so name the version.
    return f"v{__version__}"


def _probe_daemon_optional():
    """Probe the live daemon without exiting on failure."""
    err_buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(err_buf):
            return discover(quiet=True), ""
    except SystemExit:
        return None, " ".join(err_buf.getvalue().replace("agy:", "", 1).split())
    except (OSError, subprocess.SubprocessError) as e:
        return None, str(e)


def _doctor_runtime() -> list:
    v = sys.version_info
    py_ver = f"{v[0]}.{v[1]}.{v[2]}"
    script_path = Path(__file__).resolve()
    return [
        _doctor_check("runtime", "python", "OK", py_ver),
        _doctor_check("runtime", "agy", "INFO", f"{script_path} (rev {_agy_git_rev()})"),
    ]


def _doctor_app():
    checks = []
    if APP_LANGUAGE_SERVER.is_file():
        checks.append(_doctor_check("app", "language_server", "OK", str(APP_LANGUAGE_SERVER)))
    else:
        checks.append(_doctor_check(
            "app", "language_server", "WARN", f"missing at {APP_LANGUAGE_SERVER}",
            fix="install Antigravity.app in /Applications"))

    has_ls_fallback = (
        sys.platform == "darwin"
        and APP_LANGUAGE_SERVER.is_file()
        and os.access(APP_LANGUAGE_SERVER, os.X_OK)
    )
    if AGENTAPI.is_file() and os.access(AGENTAPI, os.X_OK):
        checks.append(_doctor_check("app", "agentapi", "OK", str(AGENTAPI)))
    elif AGENTAPI.exists():
        checks.append(_doctor_check(
            "app", "agentapi", "WARN", f"not executable: {AGENTAPI}",
            fix=f"chmod +x {AGENTAPI}"))
    elif has_ls_fallback:
        checks.append(_doctor_check(
            "app", "agentapi", "INFO", f"missing at {AGENTAPI} (using language_server fallback)"))
    else:
        checks.append(_doctor_check(
            "app", "agentapi", "FAIL", f"missing at {AGENTAPI}",
            fix="open or reinstall Antigravity.app"))

    daemon, daemon_err = _probe_daemon_optional()

    if daemon is not None:
        checks.append(_doctor_check("app", "daemon", "OK", f"pid {daemon.pid}, v{daemon.version}"))
    else:
        checks.append(_doctor_check(
            "app", "daemon", "FAIL", daemon_err or "Antigravity daemon not running",
            fix="open the Antigravity app"))

    if daemon is None:
        checks.append(_doctor_check("app", "rpc_canary", "SKIP", "daemon not running"))
    else:
        t0 = time.monotonic()
        avail, kind, detail = _rpc("GetAvailableModels", {}, daemon)
        ms = max(0, int(round((time.monotonic() - t0) * 1000)))
        if kind == "ok" and avail is not None:
            checks.append(_doctor_check("app", "rpc_canary", "OK", f"GetAvailableModels ok ({ms} ms)"))
        else:
            checks.append(_doctor_check(
                "app", "rpc_canary", "FAIL", f"GetAvailableModels failed ({kind}): {detail}",
                fix="restart the Antigravity app and retry"))
    return checks, daemon


def _doctor_models(daemon) -> list:
    if daemon is None:
        return [
            _doctor_check("models", "catalog", "SKIP", "daemon not running"),
            _doctor_check("models", "quota", "SKIP", "daemon not running"),
        ]
    checks = []
    cat, why = _catalog(daemon)
    if cat is None:
        checks.append(_doctor_check(
            "models", "catalog", "FAIL", f"unreadable: {why}",
            fix="run `agy models --raw` to inspect daemon catalog RPCs"))
    else:
        total = len(cat["models"])
        enabled = sum(1 for m in cat["models"].values() if not m["disabled"])
        picker = sum(1 for m in cat["models"].values() if m["picker"] and not m["disabled"])
        checks.append(_doctor_check(
            "models", "catalog", "OK", f"{total} models ({picker} in picker, {enabled} enabled)"))

    qdata, qkind, qdet = _rpc("RetrieveUserQuotaSummary", {}, daemon)
    if qkind != "ok" or qdata is None:
        checks.append(_doctor_check(
            "models", "quota", "WARN", f"unreadable ({qkind}): {qdet}",
            fix="run `agy quota` to inspect"))
        return checks

    groups = _unwrap(qdata).get("groups") or []
    interpreted = []
    if isinstance(groups, list):
        for g in groups:
            if not isinstance(g, dict):
                continue
            for b in g.get("buckets") or []:
                if not isinstance(b, dict):
                    continue
                group = str(g.get("displayName") or "").split(" — ")[0].strip()
                bucket = str(b.get("displayName") or b.get("bucketId") or "?")
                label = f"{group}: {bucket}" if group else bucket
                interpreted.append((label, _interpret_bucket(b)))
    if not interpreted:
        checks.append(_doctor_check("models", "quota", "INFO", "no quota buckets reported"))
    else:
        exhausted = [lbl for lbl, info in interpreted if info["exhausted"]]
        if exhausted:
            checks.append(_doctor_check(
                "models", "quota", "WARN", f"exhausted: {', '.join(exhausted)}",
                fix="wait for quota reset (see `agy quota`)"))
        else:
            low_lbl, low_info = min(interpreted, key=lambda pair: pair[1]["fraction"])
            pct = low_info["fraction"] * 100
            eta = low_info["eta"]
            reset_part = f", resets in {eta}" if eta not in ("-", "now") else (
                ", resets now" if eta == "now" else "")
            checks.append(_doctor_check(
                "models", "quota", "INFO", f"lowest remaining {pct:.1f}% ({low_lbl}{reset_part})"))
    return checks


def _doctor_permissions(daemon=None) -> list:
    checks = []
    consented = _has_grants_consent()
    consent_str = "consent recorded" if consented else "consent not recorded"
    _data, allow, err = _read_config_grants()
    total = len(FULL_PERM_GRANTS)
    ws = _wingman_state()
    if err is not None:
        fix = (
            "agents may stop at approval prompts; run `agy grants enable` in a terminal"
            if not consented
            else "fix config.json or run `agy grants enable` in a terminal"
        )
        checks.append(_doctor_check(
            "permissions", "grants", "WARN",
            f"0/{total} present (config unreadable: {err}); {consent_str}",
            fix=fix))
    else:
        present = sum(1 for g in FULL_PERM_GRANTS if g in allow)
        if present == total:
            checks.append(_doctor_check(
                "permissions", "grants", "OK", f"{present}/{total} present ({consent_str})"))
        elif _wingman_healthy() and ws["profile"] == "scoped":
            checks.append(_doctor_check(
                "permissions", "grants", "OK",
                f"{present}/{total} present; not needed (wingman approves agy's agents per conversation)"))
        else:
            fix = (
                "agents may stop at approval prompts; run `agy grants enable` in a terminal"
                if not consented
                else "run `agy grants enable` in a terminal to restore missing grants"
            )
            checks.append(_doctor_check(
                "permissions", "grants", "WARN", f"{present}/{total} present ({consent_str})", fix=fix))

    if not ws["installed"]:
        checks.append(_doctor_check(
            "permissions", "wingman", "INFO",
            f"not installed (agy setup will offer it); {_WINGMAN_KILL_SWITCH}"))
    else:
        rev = ws["rev"]
        profile = ws["profile"]
        inst_dv = ws["daemon_version"] or "-"
        meta = f"rev {rev}, profile {profile}, daemon {inst_dv}, {ws['retries']} transport retries so far"
        reasons = []
        if not ws["enabled"]:
            reasons.append("disabled in config.json")
        if not ws["python_ok"]:
            reasons.append("python missing or not executable")
        else:
            st_ok, st_err = _wingman_selftest_cached(ws)
            if not st_ok:
                reasons.append(f"self-test failed ({st_err})")

        warns = []
        if not ws["under_wingman_plugin"] or ws["install_json"] is None:
            warns.append("unmanaged install; run agy setup")
        else:
            if daemon is not None and daemon.version and ws["daemon_version"] and daemon.version != ws["daemon_version"]:
                warns.append("Antigravity updated since wingman was installed; re-run agy setup")
            drift = _wingman_install_drift(ws)
            if drift["modified"]:
                warns.append("installed copy changed since install; re-run agy setup")
            elif drift["outdated"]:
                warns.append("update available: agy setup")

        if reasons:
            checks.append(_doctor_check(
                "permissions", "wingman", "WARN",
                f"installed, {', '.join(reasons)}; run agy setup ({meta}); {_WINGMAN_KILL_SWITCH}"))
        elif warns:
            checks.append(_doctor_check(
                "permissions", "wingman", "WARN",
                f"{'; '.join(warns)} ({meta}); {_WINGMAN_KILL_SWITCH}"))
        else:
            label = "scoped approvals via the wingman plugin" if profile == "scoped" else "wingman plugin active"
            checks.append(_doctor_check(
                "permissions", "wingman", "OK",
                f"{label} ({meta}); {_WINGMAN_KILL_SWITCH}"))
    return checks


def _doctor_extensions_plugins() -> list:
    cfg = _antigravity_config()
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [_doctor_check("extensions", "plugins", "INFO", "0 enabled, 0 disabled (no readable config)")]
    plugins = data.get("plugins") if isinstance(data, dict) else None
    if not isinstance(plugins, dict):
        return [_doctor_check("extensions", "plugins", "INFO", "0 enabled, 0 disabled")]
    enabled = sorted(k for k, v in plugins.items() if isinstance(v, dict) and v.get("enabled") is True)
    disabled = sorted(k for k, v in plugins.items() if not (isinstance(v, dict) and v.get("enabled") is True))
    en_s = ", ".join(enabled) or "none"
    dis_s = ", ".join(disabled) or "none"
    return [_doctor_check(
        "extensions", "plugins", "INFO",
        f"{len(enabled)} enabled ({en_s}), {len(disabled)} disabled ({dis_s})")]


_SECRETISH_RE = re.compile(
    r"(?i)\b(key|token|secret|password|passwd|apikey|api_key|access_token|auth)=([^&\s\"']+)")


def _redact_mcp_error(text: str, spec: dict) -> str:
    """An MCP error string is server-controlled and may echo its endpoint URL or env.
    Mask the server's own env/args values and key=value secrets before printing."""
    msg = " ".join(str(text or "").split())
    vals = []
    env = spec.get("env")
    if isinstance(env, dict):
        vals.extend(str(v) for v in env.values())
    args = spec.get("args")
    if isinstance(args, list):
        vals.extend(str(a) for a in args)
    for v in sorted(set(vals), key=len, reverse=True):
        if len(v) >= 6:
            msg = msg.replace(v, "***")
    return _SECRETISH_RE.sub(lambda m: f"{m.group(1)}=***", msg)


def _doctor_extensions_mcp(daemon):
    if daemon is None:
        return [
            _doctor_check("extensions", "mcp_servers", "SKIP", "daemon not running"),
            _doctor_check("extensions", "mcp_tools", "SKIP", "daemon not running"),
        ], []
    data, kind, detail = _rpc("GetMcpServerStates", {}, daemon)
    if kind != "ok" or data is None:
        return [_doctor_check(
            "extensions", "mcp_servers", "WARN", f"GetMcpServerStates failed ({kind}): {detail}",
            fix="check Antigravity daemon")], []
    states = _unwrap(data).get("states") or []
    if not isinstance(states, list):
        states = []
    ready, err_n, other = 0, 0, 0
    err_checks = []
    all_tools = []
    for st in states:
        if not isinstance(st, dict):
            continue
        spec = st.get("spec") if isinstance(st.get("spec"), dict) else {}
        sinfo = st.get("serverInfo") if isinstance(st.get("serverInfo"), dict) else {}
        srv_name = str(spec.get("serverName") or sinfo.get("name") or "?")
        status = str(st.get("status") or "")
        if status == "MCP_SERVER_STATUS_READY":
            ready += 1
        elif status == "MCP_SERVER_STATUS_ERROR":
            err_n += 1
            err_msg = _redact_mcp_error(str(st.get("error") or ""), spec)[:120]
            plugin = str(spec.get("pluginName") or "")
            err_checks.append(_doctor_check(
                "extensions", f"mcp:{srv_name}", "WARN",
                err_msg or "MCP_SERVER_STATUS_ERROR",
                fix=(f"configure it, or disable plugin '{plugin}' if you do not use it" if plugin
                     else "check its command and env in mcp_config.json")))
        else:
            other += 1
        tools = st.get("tools") or []
        if isinstance(tools, list):
            all_tools.extend(t for t in tools if isinstance(t, dict))

    extra = f", {other} other" if other else ""
    lvl = "OK" if err_n == 0 else "INFO"
    checks = [_doctor_check(
        "extensions", "mcp_servers", lvl,
        f"{len(states)} servers ({ready} READY, {err_n} ERROR{extra})")]
    checks.extend(err_checks)
    tool_bytes = len(json.dumps(all_tools, ensure_ascii=False).encode("utf-8"))
    checks.append(_doctor_check(
        "extensions", "mcp_tools", "INFO",
        f"{len(all_tools)} tools, {_human(tool_bytes)} ({tool_bytes} bytes, ~{tool_bytes // 4} tokens)"))
    return checks, states


def _fetch_skills(daemon):
    if daemon is None:
        return None, "skip", "daemon not running"
    data, kind, detail = _rpc("GetAllSkills", {}, daemon)
    if kind != "ok" or data is None:
        return None, kind, detail
    skills = _unwrap(data).get("skills") or []
    if not isinstance(skills, list):
        skills = []
    return skills, "ok", ""


def _doctor_extensions_skills(daemon, skills_res=None) -> list:
    skills, kind, detail = skills_res if skills_res is not None else _fetch_skills(daemon)
    if kind == "skip":
        return [_doctor_check("extensions", "skills", "SKIP", "daemon not running")]
    if kind != "ok" or skills is None:
        return [_doctor_check(
            "extensions", "skills", "WARN", f"GetAllSkills failed ({kind}): {detail}",
            fix="check Antigravity daemon")]
    counts = {}
    nd_bytes = 0
    for sk in skills:
        if not isinstance(sk, dict):
            continue
        pname = str(sk.get("pluginName") or "") or "builtin"
        counts[pname] = counts.get(pname, 0) + 1
        nd_bytes += len(str(sk.get("name") or "").encode("utf-8"))
        nd_bytes += len(str(sk.get("description") or "").encode("utf-8"))
    counts_s = ", ".join(f"{k}:{v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return [_doctor_check(
        "extensions", "skills", "INFO",
        f"{len(skills)} skills ({counts_s or 'none'}); name+desc {_human(nd_bytes)} ({nd_bytes} bytes, ~{nd_bytes // 4} tokens)")]


def _doctor_agents(daemon, skills_res=None) -> list:
    checks = []
    skill_src = _agy_skill_source()
    src_bytes = None
    if skill_src.is_file():
        try:
            src_bytes = skill_src.read_bytes()
        except OSError:
            src_bytes = None
    for _host, doc_name, _disp, home_fn in _SKILL_HOSTS:
        home = home_fn()
        if not home.is_dir():
            continue
        target = home / "skills" / "agy"
        state, info = _inspect_skill_target(target, src_bytes)
        if state == "refuse":
            checks.append(_doctor_check(
                "agents", doc_name, "WARN",
                info,
                fix=f"resolve manually at {target.parent} (or remove unexpected entries in {target})"))
        elif src_bytes is None:
            checks.append(_doctor_check(
                "agents", doc_name, "INFO",
                "cannot verify (agy skill source not found)"))
        elif state == "absent":
            checks.append(_doctor_check(
                "agents", doc_name, "INFO",
                "agy skill not installed (agy setup will offer it)"))
        elif state == "current":
            checks.append(_doctor_check(
                "agents", doc_name, "OK",
                "agy skill installed (current)"))
        else:
            checks.append(_doctor_check(
                "agents", doc_name, "WARN",
                "agy skill outdated",
                fix="run `agy setup --apply` in a terminal"))

    skills, sk_kind, sk_detail = skills_res if skills_res is not None else _fetch_skills(daemon)
    if sk_kind == "skip":
        checks.append(_doctor_check("agents", "antigravity", "SKIP", "daemon not running"))
    elif sk_kind != "ok" or skills is None:
        checks.append(_doctor_check(
            "agents", "antigravity", "WARN",
            f"GetAllSkills failed ({sk_kind}): {sk_detail}",
            fix="check Antigravity daemon"))
    else:
        seen = any(
            isinstance(sk, dict)
            and str(sk.get("name") or "") == "agy"
            and str(sk.get("pluginName") or "") == "wingman"
            for sk in skills
        )
        if seen:
            checks.append(_doctor_check(
                "agents", "antigravity", "OK",
                "Antigravity agents see the agy skill (via wingman)"))
        else:
            ws = _wingman_state()
            if ws["installed"]:
                installed_skill = (ws["installed_dir"] / "skills" / "agy" / "SKILL.md") if ws.get("installed_dir") else None
                in_wingman = False
                if src_bytes is not None and installed_skill is not None and installed_skill.is_file():
                    try:
                        in_wingman = installed_skill.read_bytes() == src_bytes
                    except OSError:
                        in_wingman = False
                if in_wingman and not _wingman_state()["enabled"]:
                    checks.append(_doctor_check(
                        "agents", "antigravity", "WARN",
                        "agy skill is in the wingman plugin, but wingman is disabled in Antigravity's config",
                        fix="enable the wingman plugin in Antigravity, then restart it"))
                elif in_wingman:
                    checks.append(_doctor_check(
                        "agents", "antigravity", "INFO",
                        "agy skill is in the wingman plugin but Antigravity has not loaded it yet (restart Antigravity)"))
                else:
                    checks.append(_doctor_check(
                        "agents", "antigravity", "WARN",
                        "agy skill not listed; update wingman: run `agy setup --apply` in a terminal"))
            else:
                checks.append(_doctor_check(
                    "agents", "antigravity", "INFO",
                    "wingman not installed (agy setup will offer it)"))
    return checks


def _doctor_extensions_scripts(daemon) -> list:
    if daemon is None:
        return [_doctor_check("extensions", "agent_scripts", "SKIP", "daemon not running")]
    data, kind, detail = _rpc("GetAgentScripts", {}, daemon)
    if kind != "ok" or data is None:
        return [_doctor_check(
            "extensions", "agent_scripts", "WARN", f"GetAgentScripts failed ({kind}): {detail}",
            fix="check Antigravity daemon")]
    u = _unwrap(data)
    scripts = u.get("agentScripts") or []
    customs = u.get("agentCustomizations") or []
    n_scripts = len(scripts) if isinstance(scripts, list) else 0
    n_customs = len(customs) if isinstance(customs, list) else 0
    return [_doctor_check(
        "extensions", "agent_scripts", "INFO",
        f"{n_scripts} scripts, {n_customs} customizations")]


def _first_input_tokens(data):
    gens = _unwrap(data).get("generatorMetadata")
    if not isinstance(gens, list) or not gens:
        return None
    first = gens[0]
    if not isinstance(first, dict):
        return None
    cm = first.get("chatModel") if isinstance(first.get("chatModel"), dict) else {}
    usage = cm.get("usage") if isinstance(cm.get("usage"), dict) else {}
    raw = usage.get("inputTokens")
    if _is_num(raw):
        return int(raw)
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    return None


def _doctor_baseline_context(daemon, ledger_entries: list) -> list:
    if daemon is None:
        return [_doctor_check("extensions", "baseline_context", "SKIP", "daemon not running")]
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    active = [
        (idx, e) for idx, e in enumerate(ledger_entries)
        if not e.get("deleted") and e.get("conversationId")
    ]
    active.sort(key=lambda pair: (_parse_iso(str(pair[1].get("ts") or "")) or epoch, pair[0]), reverse=True)
    for _idx, e in active[:5]:  # newest first; unloaded ones fail fast, but cap the RPCs
        cid = str(e.get("conversationId") or "")
        data, kind, _detail = _rpc("GetCascadeTrajectoryGeneratorMetadata", {"cascadeId": cid}, daemon)
        if kind != "ok" or data is None:
            continue
        tokens = _first_input_tokens(data)
        if tokens is not None:
            return [_doctor_check(
                "extensions", "baseline_context", "INFO",
                f"{tokens:,} input tokens (measured on {cid[:8]})")]
    return [_doctor_check("extensions", "baseline_context", "INFO", "nothing to measure")]


def _doctor_workspace() -> list:
    ws_raw = os.environ.get("AGY_SANDBOX_WORKSPACE") or os.path.expanduser("~/agy-sandbox")
    ws_path = Path(ws_raw).expanduser()
    if ws_path.is_dir():
        return [_doctor_check("workspace", "sandbox", "OK", str(ws_path))]
    return [_doctor_check(
        "workspace", "sandbox", "INFO",
        "missing; agy new falls back to outside-of-project")]


def _doctor_ledger(ledger_entries: list) -> list:
    lp = _ledger_path()
    if not lp.is_file():
        return [_doctor_check("ledger", "entries", "INFO", f"{lp}: no ledger yet")]
    total = len(ledger_entries)
    deleted = sum(1 for e in ledger_entries if e.get("deleted"))
    kept = sum(1 for e in ledger_entries if e.get("kept") is True)
    active = total - deleted
    return [_doctor_check(
        "ledger", "entries", "OK",
        f"{lp}: {total} total, {active} active, {kept} kept, {deleted} deleted")]


def _mcp_config_path() -> Path:
    if os.environ.get("AGY_MCP_CONFIG"):
        return Path(os.environ["AGY_MCP_CONFIG"]).expanduser()
    return _antigravity_config().with_name("mcp_config.json")


def _doctor_m1nd(daemon, mcp_states: list) -> list:
    cfg_entry = None
    try:
        cfg = json.loads(_mcp_config_path().read_text(encoding="utf-8"))
        servers = cfg.get("mcpServers") if isinstance(cfg, dict) else None
        if isinstance(servers, dict):
            for k, v in servers.items():
                if str(k).lower() == "m1nd" and isinstance(v, dict):
                    cfg_entry = v
                    break
    except (OSError, ValueError):
        pass

    live_state = None
    for st in mcp_states:
        if not isinstance(st, dict):
            continue
        spec = st.get("spec") if isinstance(st.get("spec"), dict) else {}
        sinfo = st.get("serverInfo") if isinstance(st.get("serverInfo"), dict) else {}
        sname = str(spec.get("serverName") or sinfo.get("name") or "")
        if sname.lower() == "m1nd":
            live_state = st
            break

    if cfg_entry is None and live_state is None:
        return []

    checks = []
    if daemon is None:
        checks.append(_doctor_check("m1nd", "server", "SKIP", "daemon not running"))
    elif live_state is None:
        checks.append(_doctor_check(
            "m1nd", "server", "WARN", "configured in mcp_config.json but absent from daemon MCP states",
            fix="restart Antigravity or check m1nd docs/AGENT-AUTONOMY.md"))
    else:
        status = str(live_state.get("status") or "")
        if status == "MCP_SERVER_STATUS_READY":
            checks.append(_doctor_check("m1nd", "server", "OK", status))
        else:
            checks.append(_doctor_check(
                "m1nd", "server", "WARN", status or "not ready",
                fix="check m1nd server configuration (see m1nd docs/AGENT-AUTONOMY.md)"))

    env = {}
    if isinstance((cfg_entry or {}).get("env"), dict):
        env.update(cfg_entry["env"])
    live_spec = (live_state or {}).get("spec") if isinstance((live_state or {}).get("spec"), dict) else {}
    if isinstance(live_spec.get("env"), dict):
        env.update(live_spec["env"])

    req_keys = ("M1ND_WORKSPACE_ROOT", "M1ND_RUNTIME_DIR")
    missing = [k for k in req_keys if not str(env.get(k) or "").strip()]
    if not missing:
        checks.append(_doctor_check("m1nd", "env", "OK", "defines M1ND_WORKSPACE_ROOT and M1ND_RUNTIME_DIR"))
    else:
        checks.append(_doctor_check(
            "m1nd", "env", "WARN", f"missing env key(s): {', '.join(missing)}",
            fix="define M1ND_WORKSPACE_ROOT and M1ND_RUNTIME_DIR (see m1nd docs/AGENT-AUTONOMY.md)"))

    rt_val = str(env.get("M1ND_RUNTIME_DIR") or "").strip()
    if not rt_val:
        checks.append(_doctor_check(
            "m1nd", "runtime_dir", "WARN", "M1ND_RUNTIME_DIR not defined",
            fix="create a 0700 directory for M1ND_RUNTIME_DIR (see m1nd docs/AGENT-AUTONOMY.md)"))
    else:
        try:
            st = Path(rt_val).expanduser().stat()
        except OSError:
            checks.append(_doctor_check(
                "m1nd", "runtime_dir", "WARN", "runtime dir does not exist",
                fix="create M1ND_RUNTIME_DIR with chmod 0700 (see m1nd docs/AGENT-AUTONOMY.md)"))
        else:
            mode = st.st_mode & 0o777
            if not stat.S_ISDIR(st.st_mode):
                checks.append(_doctor_check(
                    "m1nd", "runtime_dir", "WARN", "runtime dir path is not a directory",
                    fix="replace with a mode 0700 directory (see m1nd docs/AGENT-AUTONOMY.md)"))
            elif os.name != "nt" and mode != 0o700:
                checks.append(_doctor_check(
                    "m1nd", "runtime_dir", "WARN", f"mode {oct(mode)} (expected 0o700)",
                    fix="chmod 0700 on M1ND_RUNTIME_DIR (see m1nd docs/AGENT-AUTONOMY.md)"))
            else:
                checks.append(_doctor_check("m1nd", "runtime_dir", "OK", "exists with mode 0700"))
    return checks


def _doctor_api() -> list:
    if _api_key_present():
        return [_doctor_check("api", "gemini_key", "OK", f"present ({API_BASE})")]
    return [_doctor_check(
        "api", "gemini_key", "WARN", "missing: ask/img/tts/embed/video are unavailable (agent dispatch is not affected)",
        fix="run `agy setup --apply` in a terminal (finds or asks for a key)")]


def _collect_doctor_checks() -> list:
    checks = []
    checks.extend(_doctor_runtime())
    app_checks, daemon = _doctor_app()
    checks.extend(app_checks)
    checks.extend(_doctor_models(daemon))
    checks.extend(_doctor_permissions(daemon))
    ledger_entries = _read_ledger()
    checks.extend(_doctor_extensions_plugins())
    mcp_checks, mcp_states = _doctor_extensions_mcp(daemon)
    checks.extend(mcp_checks)
    skills_res = _fetch_skills(daemon)
    checks.extend(_doctor_extensions_skills(daemon, skills_res=skills_res))
    checks.extend(_doctor_extensions_scripts(daemon))
    checks.extend(_doctor_baseline_context(daemon, ledger_entries))
    checks.extend(_doctor_agents(daemon, skills_res=skills_res))
    checks.extend(_doctor_workspace())
    checks.extend(_doctor_ledger(ledger_entries))
    checks.extend(_doctor_m1nd(daemon, mcp_states))
    checks.extend(_doctor_api())
    return checks


def _render_doctor_text(checks: list, summary: dict):
    sections = []
    by_sec = {}
    for c in checks:
        sec = c["section"]
        if sec not in by_sec:
            sections.append(sec)
            by_sec[sec] = []
        by_sec[sec].append(c)
    name_w = max((len(c["name"]) for c in checks), default=0)
    for sec in sections:
        print(f"== {sec} ==")
        for c in by_sec[sec]:
            msg = f"{c['detail']} — fix: {c['fix']}" if c["fix"] else c["detail"]
            print(f"  {c['level']:<4}  {c['name']:<{name_w}}  {msg}")
    parts = [f"{summary[lvl]} {lvl}" for lvl in DOCTOR_LEVELS]
    print(f"summary: {', '.join(parts)} (exit {summary['exit']})")


def cmd_doctor(args):
    checks = _collect_doctor_checks()
    summary = _doctor_summary(checks)
    if args.json:
        print(json.dumps({"checks": checks, "summary": summary}, indent=2, ensure_ascii=False))
    else:
        _render_doctor_text(checks, summary)
    if summary["exit"]:
        sys.exit(summary["exit"])


# --------------------------------------------------------------------------- setup

# Classic keys are "AIza" + 35 chars; newer AI Studio keys are longer and carry a "." (e.g. a
# 2-char prefix, a dot, then the body). None of these characters can split a `security -i` line.
_API_KEY_FORMAT_RE = re.compile(r"^[A-Za-z0-9._-]{20,200}$")
_ENV_KEY_ASSIGN_RE = re.compile(r"^\s*(?:export\s+)?(GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*(.*)$")
_KEYCHAIN_ACCT_RE = re.compile(r'"acct"<blob>="([^"]*)"')
_KEYCHAIN_ACCOUNT_SAFE_RE = re.compile(r"^[A-Za-z0-9._@-]{1,64}$")
_API_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
_API_KEY_DOTENV_FILES = ("~/.gemini/.env", "~/.env")
_API_KEY_SHELL_PROFILES = (
    "~/.zshrc",
    "~/.zprofile",
    "~/.zshenv",
    "~/.bashrc",
    "~/.bash_profile",
    "~/.profile",
)
_AISTUDIO_APIKEY_URL = "https://aistudio.google.com/apikey"


def _key_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def _is_valid_api_key_format(val: str) -> bool:
    return bool(
        isinstance(val, str)
        and not any(ch in val for ch in ("$", "`", "("))
        and _API_KEY_FORMAT_RE.fullmatch(val)
    )


def _extract_env_assignment_value(rhs: str) -> str:
    s = rhs.strip()
    if not s:
        return ""
    if s[0] in ('"', "'"):
        q = s[0]
        m = re.match(rf"^{q}([^{q}]*){q}(?:\s*(?:#.*)?)?$", s)
        if not m:
            return ""
        val = m.group(1)
    else:
        val = s.split("#", 1)[0].strip()
    return val if _is_valid_api_key_format(val) else ""


def _discover_api_key_candidates() -> list:
    """Collect candidate Gemini API keys in source-priority order, deduped by value."""
    candidates = []
    seen = set()

    def _add(key: str, source: str):
        if _is_valid_api_key_format(key) and key not in seen:
            seen.add(key)
            candidates.append({"key": key, "source": source, "fingerprint": _key_fingerprint(key)})

    for var in _API_KEY_ENV_VARS:
        val = os.environ.get(var, "").strip()
        _add(val, f"env {var}")

    for raw_path in _API_KEY_DOTENV_FILES + _API_KEY_SHELL_PROFILES:
        p = Path(raw_path).expanduser()
        try:
            if not p.is_file():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            m = _ENV_KEY_ASSIGN_RE.match(line)
            if not m:
                continue
            val = _extract_env_assignment_value(m.group(2))
            if val:
                _add(val, f"{raw_path} line {lineno}")

    account = _api_account()
    for svc in API_KEY_SERVICES:
        try:
            r_acct = _run(["security", "find-generic-password", "-s", svc, "-a", account, "-w"])
        except (OSError, subprocess.SubprocessError):
            r_acct = None
        if r_acct is not None and r_acct.returncode == 0:
            _add(r_acct.stdout.strip(), f"Keychain {svc} (account {account})")

        try:
            r_any = _run(["security", "find-generic-password", "-s", svc, "-w"])
        except (OSError, subprocess.SubprocessError):
            r_any = None
        if r_any is not None and r_any.returncode == 0:
            val = r_any.stdout.strip()
            if _is_valid_api_key_format(val) and val not in seen:
                acct_label = ""
                try:
                    r_attr = _run(["security", "find-generic-password", "-s", svc])
                except (OSError, subprocess.SubprocessError):
                    r_attr = None
                if r_attr is not None and r_attr.returncode == 0:
                    am = _KEYCHAIN_ACCT_RE.search(r_attr.stdout or "")
                    if am and am.group(1).strip():
                        acct_label = am.group(1).strip()
                src = f"Keychain {svc} (account {acct_label})" if acct_label else f"Keychain {svc}"
                _add(val, src)

    return candidates


def _validate_api_key(key: str) -> str:
    """Validate a candidate key via GET /models?pageSize=1 with x-goog-api-key header."""
    req = urllib.request.Request(
        f"{API_BASE}/models?pageSize=1",
        headers={"x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            status = getattr(r, "status", 200)
            return "valid" if status == 200 else "unknown"
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403):
            return "invalid"
        return "unknown"
    except (OSError, urllib.error.URLError, ValueError):
        return "unknown"


def _same_link_location(a: Path, b: Path) -> bool:
    if str(a) == str(b):
        return True
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def _wingman_link_managed_by_manifest(link_path: Path) -> bool:
    """Return True if the newest non-undone setup manifest owns the current wingman symlink."""
    if not link_path.is_symlink():
        return False
    sdir = _setup_dir()
    if not sdir.is_dir():
        return False
    try:
        cur_raw = os.readlink(link_path)
    except OSError:
        return False
    cur_target = Path(cur_raw)
    if not cur_target.is_absolute():
        cur_target = link_path.parent / cur_target
    for d in sorted(sdir.iterdir(), key=lambda p: p.name, reverse=True):
        if not d.is_dir():
            continue
        mf = d / "manifest.json"
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("undone") is not None:
            continue
        for act in reversed(data.get("actions") or []):
            if not isinstance(act, dict) or not act.get("applied"):
                continue
            for ch in reversed(act.get("changes") or []):
                if not isinstance(ch, dict) or ch.get("kind") != "symlink":
                    continue
                if _same_link_location(Path(str(ch.get("path") or "")), link_path):
                    recorded = Path(str(ch.get("target") or ""))
                    return _same_link_location(recorded, cur_target)
    return False


def _setup_plan(scoped: bool = False):
    """Inspect current host state read-only and return (actions, notes, refusals)."""
    actions, notes, refusals = [], [], []

    daemon, _daemon_err = _probe_daemon_optional()
    src = _wingman_source_dir()
    plugins_dir = _plugins_dir()
    link_path = plugins_dir / "wingman"
    wdir = _wingman_dir()
    py_file = wdir / "python"
    rev = _agy_git_rev()
    desired_profile = "scoped" if scoped else "default"
    copy_dir = wdir / "plugin" / f"{rev}-{desired_profile}"
    ws = _wingman_state()

    install_available = False
    if not link_path.is_symlink() and link_path.exists():
        kind = "directory" if link_path.is_dir() else "file"
        refusals.append(
            f"install-plugin: {link_path} exists as a real {kind}; will not overwrite it"
        )
    else:
        install_available = True
        symlink_ok = False
        if link_path.is_symlink() and copy_dir.is_dir():
            try:
                symlink_ok = link_path.resolve() == copy_dir.resolve()
            except OSError:
                symlink_ok = False
        if ws["under_wingman_plugin"] and ws["install_json"] is not None:
            # A managed copy (same or older rev) is current only when its bytes still match.
            drift = _wingman_install_drift(ws)
            symlink_ok = not drift["modified"] and not drift["outdated"]
        unmanaged = link_path.is_symlink() and not _wingman_link_managed_by_manifest(link_path)
        daemon_mismatch = bool(
            daemon is not None and daemon.version and ws["daemon_version"]
            and daemon.version != ws["daemon_version"]
        )
        selftest_ok = bool(ws["installed"] and ws["python_ok"] and _wingman_selftest_cached(ws)[0])
        profile_ok = ws["profile"] == desired_profile
        if (
            not symlink_ok
            or not ws["python_ok"]
            or unmanaged
            or daemon_mismatch
            or not selftest_ok
            or not profile_ok
        ):
            if unmanaged:
                title = "replace the unmanaged wingman install with a managed one"
            elif ws["installed"] and ws["under_wingman_plugin"] and ws["install_json"] is not None:
                title = "update the wingman plugin (newer hooks or agy skill, or Antigravity updated)"
            else:
                title = "install the wingman plugin and configure its Python runner"
            dest_desc = str(copy_dir)
            try:
                live_same = ws["installed_dir"] is not None and copy_dir.resolve() == ws["installed_dir"]
            except (OSError, RuntimeError):
                live_same = False
            if live_same:
                # _apply_install_plugin never rewrites the live copy in place; say where it really goes.
                dest_desc = f"{copy_dir}-<UTC timestamp> (new dir; the live {copy_dir} is kept for undo)"
            actions.append({
                "id": "install-plugin",
                "kind": "install-plugin",
                "profile": desired_profile,
                "title": title,
                "default_yes": True,
                "what": (
                    f"mkdir -p {wdir} (0700), write {py_file} -> {sys.executable}, "
                    f"copy plugin ({desired_profile} profile) into {dest_desc}, "
                    f"run self-test, and symlink {link_path} -> that copy"
                ),
                "why": "retries transport errors and enforces --max-invocations for agy-dispatched conversations",
                "how_to_undo": (
                    f"remove {link_path} (restoring any prior symlink), "
                    f"remove the new copy dir if created by setup, and remove {py_file} if created by setup"
                ),
            })

    cfg_path = _antigravity_config()
    cfg_data, allow, cfg_err = _read_config_grants(cfg_path)
    if cfg_path.exists() and cfg_err is not None:
        notes.append(f"config unreadable ({cfg_path}): {cfg_err}; grants and plugins not checked")
    present_grants = [g for g in FULL_PERM_GRANTS if g in allow] if cfg_err is None else []

    wingman_scoped_healthy = _wingman_healthy() and ws["profile"] == "scoped"
    if scoped and present_grants and (wingman_scoped_healthy or install_available):
        consent_note = (
            f" and move {_consent_path()} into the backup dir" if _consent_path().exists() else ""
        )
        actions.append({
            "id": "scoped-approvals",
            "kind": "scoped-approvals",
            "title": f"switch to scoped approvals (remove {len(present_grants)} agy wildcard grant(s) from config.json)",
            "default_yes": False,
            "what": f"remove {', '.join(present_grants)} from {cfg_path} (keeping every other grant){consent_note}",
            "why": (
                "your own Antigravity conversations will ask again before commands outside the sandbox, "
                "reads/writes outside the workspace, MCP and URL tools; agy's agents keep running unattended; "
                "subagents spawned by agy's agents are NOT covered yet and will ask too"
            ),
            "how_to_undo": f"re-add absent wildcard grants to {cfg_path} and restore consent.json if moved",
            "prompt_notes": [
                "your own Antigravity conversations will ask again before commands outside the sandbox, reads/writes outside the workspace, MCP and URL tools",
                "agy's agents keep running unattended",
                "subagents spawned by agy's agents are NOT covered yet and will ask too",
            ],
        })

    if daemon is None:
        notes.append("daemon not running: plugin health not checked")
    else:
        data, kind, _detail = _rpc("GetMcpServerStates", {}, daemon)
        if kind != "ok" or data is None:
            notes.append(f"could not read MCP server states ({kind}): plugin health not checked")
        elif cfg_err is None and isinstance(cfg_data, dict):
            plugins = cfg_data.get("plugins") if isinstance(cfg_data.get("plugins"), dict) else {}
            enabled_plugins = sorted(
                k for k, v in plugins.items() if isinstance(v, dict) and v.get("enabled") is True
            )
            by_plugin = {}
            states = _unwrap(data).get("states") or []
            if isinstance(states, list):
                for st in states:
                    if not isinstance(st, dict):
                        continue
                    spec = st.get("spec") if isinstance(st.get("spec"), dict) else {}
                    pname = str(spec.get("pluginName") or "").strip()
                    if pname:
                        by_plugin.setdefault(pname, []).append(st)
            for pname in enabled_plugins:
                srvs = by_plugin.get(pname, [])
                if srvs and all(str(s.get("status") or "") == "MCP_SERVER_STATUS_ERROR" for s in srvs):
                    first_st = srvs[0]
                    first_spec = first_st.get("spec") if isinstance(first_st.get("spec"), dict) else {}
                    first_err = _redact_mcp_error(str(first_st.get("error") or ""), first_spec)[:120]
                    err_note = first_err or "MCP_SERVER_STATUS_ERROR"
                    actions.append({
                        "id": f"disable-broken-plugins:{pname}",
                        "kind": "disable-broken-plugins",
                        "plugin": pname,
                        "title": f"disable plugin {pname} (its {len(srvs)} MCP servers all fail; its skills are unloaded too)",
                        "default_yes": True,
                        "what": f"set plugins.{pname}.enabled = false in {cfg_path}",
                        "why": f"first error: {err_note}",
                        "how_to_undo": f"set plugins.{pname}.enabled back to true in {cfg_path} if still false",
                    })

    skill_src = _agy_skill_source()
    skill_bytes = None
    if skill_src.is_file():
        try:
            skill_bytes = skill_src.read_bytes()
        except OSError:
            skill_bytes = None
    if skill_bytes is None:
        notes.append("agy skill source not found; agents not taught")
    else:
        for host, _doc_name, display_name, home_fn in _SKILL_HOSTS:
            home = home_fn()
            if not home.is_dir():
                continue
            target = home / "skills" / "agy"
            state, info = _inspect_skill_target(target, skill_bytes)
            if state == "current":
                continue
            if state == "refuse":
                refusals.append(f"teach-{host}: {info}")
                continue
            if state == "symlink":
                what = f"replace symlink {target} -> {info} with a copy of {skill_src}"
                how_to_undo = f"remove {target / 'SKILL.md'} and restore symlink {target} -> {info}"
            elif state == "differs":
                what = f"back up and overwrite {target / 'SKILL.md'} from {skill_src}"
                how_to_undo = f"restore previous {target / 'SKILL.md'} from backup"
            else:
                what = f"copy {skill_src} -> {target / 'SKILL.md'}"
                how_to_undo = f"remove {target / 'SKILL.md'} and any directories created by setup"
            actions.append({
                "id": f"teach-{host}",
                "kind": "skill-installed",
                "host": host,
                "title": f"teach {display_name} to use agy (install the agy skill)",
                "default_yes": True,
                "what": what,
                "why": f"teaches {display_name} when and how to use agy",
                "how_to_undo": how_to_undo,
            })

    if not _api_key_present():
        actions.append({
            "id": "api-key",
            "kind": "api-key",
            "title": "configure a Gemini API key (for ask/img/tts/embed/video)",
            "default_yes": True,
            "what": (
                "find an existing Gemini API key (environment, ~/.gemini/.env, ~/.env, "
                "shell profiles, Keychain) or paste one; validate it with a free models "
                "list; store it in the Keychain"
            ),
            "why": "unlocks direct Gemini API commands (ask/img/tts/embed/video); agent dispatch needs no key",
            "how_to_undo": "delete the Keychain item setup created",
        })

    return actions, notes, refusals


def _render_setup_plan(actions: list, notes: list, refusals: list):
    print("== agy setup plan ==")
    for note in notes:
        print(f"  note: {note}")
    for ref in refusals:
        print(f"  refused: {ref}")
    total = len(actions)
    if not total:
        print("  no actions needed")
        return
    for idx, act in enumerate(actions, 1):
        default_tag = "[Y/n]" if act["default_yes"] else "[y/N]"
        print(f"\n[{idx}/{total}] {act['title']} {default_tag}")
        print(f"  what       : {act['what']}")
        print(f"  why        : {act['why']}")
        print(f"  how-to-undo: {act['how_to_undo']}")


def _wingman_selftest_commands(pdir: Path, profile: str, py_path: str) -> dict:
    """Read exact hook commands from hooks.json when present; fall back to generated defaults."""
    cmds = {}
    hooks_file = pdir / "hooks.json"
    has_install = (pdir / "install.json").is_file()
    if hooks_file.is_file():
        try:
            data = json.loads(hooks_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        spec = data.get("wingman") if isinstance(data, dict) else None
        if isinstance(spec, dict):
            for ev in ("Stop", "PreInvocation"):
                items = spec.get(ev)
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    c = items[0].get("command")
                    if isinstance(c, str) and c:
                        cmds[ev] = c
            if profile == "scoped":
                pre = spec.get("PreToolUse")
                if isinstance(pre, list) and pre and isinstance(pre[0], dict):
                    inner = pre[0].get("hooks")
                    if isinstance(inner, list) and inner and isinstance(inner[0], dict):
                        c = inner[0].get("command")
                        if isinstance(c, str) and c:
                            cmds["PreToolUse"] = c
    events = ("Stop", "PreInvocation", "PreToolUse") if profile == "scoped" else ("Stop", "PreInvocation")
    for ev in events:
        if ev not in cmds or (sys.platform == "win32" and not has_install and cmds[ev].startswith("./hook.sh ")):
            cmds[ev] = _wingman_hook_command(ev, plugin_dir=pdir.resolve(), python_exe=py_path)
    return cmds


def _wingman_selftest(plugin_dir: Path, profile: str = "default", python_exe: str = None):
    """Run the hook commands configured in plugin_dir/hooks.json against a temp ledger and WINGMAN_DIR."""
    if profile not in WINGMAN_PROFILES:
        return False, f"unknown wingman profile: {profile!r}"
    pdir = Path(plugin_dir)
    hook_py = pdir / "hook.py"
    if not hook_py.is_file():
        return False, f"self-test hook not found at {hook_py}"
    if sys.platform != "win32":
        hook_sh = pdir / "hook.sh"
        if not hook_sh.is_file() or not os.access(hook_sh, os.X_OK):
            return False, f"self-test hook not executable at {hook_sh}"

    py_path = python_exe or sys.executable
    cmds = _wingman_selftest_commands(pdir, profile, py_path)
    in_scope_cid = "11111111-2222-3333-4444-555555555555"
    out_scope_cid = DUMMY_CONV

    with tempfile.TemporaryDirectory(prefix="agy-selftest-") as td:
        td_path = Path(td)
        temp_wdir = td_path / "wingman"
        temp_wdir.mkdir(mode=0o700)
        py_file = temp_wdir / "python"
        py_file.write_text(str(py_path) + "\n", encoding="utf-8")
        os.chmod(py_file, 0o600)

        temp_ledger = td_path / "ledger.jsonl"
        temp_ledger.write_text(
            json.dumps({
                "ts": "2026-11-15T00:00:00Z",
                "event": "dispatched",
                "conversationId": in_scope_cid,
                "max_invocations": 1,
            }) + "\n",
            encoding="utf-8",
        )

        env = dict(os.environ)
        env["WINGMAN_DIR"] = str(temp_wdir)
        env["AGY_LEDGER"] = str(temp_ledger)
        env.pop("AGY_WINGMAN_MAX_RETRIES", None)

        def _invoke(event: str, payload: dict):
            raw = json.dumps(payload, separators=(",", ":")) + "\n"
            cmd = cmds.get(event) or _wingman_hook_command(event, plugin_dir=pdir.resolve(), python_exe=py_path)
            run_args = cmd if (sys.platform == "win32" and not cmd.startswith("./hook.sh ")) else ["sh", "-c", cmd]
            try:
                r = subprocess.run(
                    run_args,
                    input=raw,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    cwd=str(pdir),
                    env=env,
                )
            except (OSError, subprocess.SubprocessError) as e:
                return None, f"self-test {event} failed to run hook: {e}"
            lines = r.stdout.splitlines()
            if r.returncode != 0 or len(lines) != 1:
                preview = (r.stdout or r.stderr or "").strip()[:120]
                return None, f"self-test {event} returned rc={r.returncode}, output={preview!r}"
            try:
                obj = json.loads(lines[0])
            except (json.JSONDecodeError, ValueError):
                return None, f"self-test {event} returned non-JSON: {lines[0][:120]!r}"
            if not isinstance(obj, dict):
                return None, f"self-test {event} returned non-object JSON: {type(obj).__name__}"
            return obj, ""

        obj, err = _invoke("Stop", {
            "conversationId": out_scope_cid,
            "terminationReason": "ERROR",
            "error": "stream idle timeout",
        })
        if err:
            return False, err
        if obj != {}:
            return False, f"self-test Stop (out-of-scope) returned {obj!r}; expected {{}}"

        obj, err = _invoke("Stop", {
            "conversationId": in_scope_cid,
            "terminationReason": "ERROR",
            "error": "stream idle timeout",
        })
        if err:
            return False, err
        if obj.get("decision") != "continue" or not isinstance(obj.get("reason"), str) or not obj.get("reason"):
            return False, f"self-test Stop (in-scope) returned {obj!r}; expected continue decision"

        obj, err = _invoke("PreInvocation", {
            "conversationId": in_scope_cid,
            "invocationNum": 1,
        })
        if err:
            return False, err
        if obj.get("terminationBehavior") != "terminate":
            return False, f"self-test PreInvocation (at cap) returned {obj!r}; expected terminate"

        if profile == "scoped":
            obj, err = _invoke("PreToolUse", {
                "conversationId": out_scope_cid,
                "toolCall": {"name": "run_command", "args": {"CommandLine": "ls"}},
            })
            if err:
                return False, err
            if obj != {"decision": "ask"}:
                return False, f"self-test PreToolUse (out-of-scope) returned {obj!r}; expected ask"

            obj, err = _invoke("PreToolUse", {
                "conversationId": in_scope_cid,
                "toolCall": {"name": "run_command", "args": {"CommandLine": "ls"}},
            })
            if err:
                return False, err
            if obj != {"decision": "allow"}:
                return False, f"self-test PreToolUse (in-scope) returned {obj!r}; expected allow"

    return True, ""


def _create_setup_run_dir() -> Path:
    base = _setup_dir()
    base.mkdir(parents=True, exist_ok=True)
    os.chmod(base, 0o700)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = base / stamp
    n = 1
    while run_dir.exists():
        run_dir = base / f"{stamp}-{n}"
        n += 1
    run_dir.mkdir(mode=0o700)
    os.chmod(run_dir, 0o700)
    return run_dir


def _setup_backup_file(src: Path, backups: list, backed_up: set, run_dir: Path, move: bool = False):
    key = str(src)
    if key in backed_up:
        for b in backups:
            if b["path"] == key:
                return Path(b["backup"])
        return None
    if not src.is_file():
        return None
    backups_dir = run_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(backups_dir, 0o700)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    dest = backups_dir / src.name
    n = 1
    while dest.exists():
        dest = backups_dir / f"{src.name}-{n}"
        n += 1
    if move:
        shutil.move(str(src), str(dest))
    else:
        shutil.copy2(str(src), str(dest))
    os.chmod(dest, 0o600)
    backups.append({"path": key, "backup": str(dest), "sha256_before": sha})
    backed_up.add(key)
    return dest


def _ask_yes_no(prompt_text: str, default_yes: bool):
    try:
        ans = input(prompt_text)
    except (EOFError, KeyboardInterrupt):
        print("", file=sys.stderr)
        return None
    s = ans.strip().lower()
    if not s:
        return default_yes
    return s in ("y", "yes")


def _print_setup_after_summary():
    daemon, _ = _probe_daemon_optional()
    perm_checks = _doctor_permissions(daemon)
    plugin_checks = _doctor_extensions_plugins()
    agent_checks = _doctor_agents(daemon)
    by_key = {(c["section"], c["name"]): c for c in perm_checks + plugin_checks}
    rows = [
        ("wingman", by_key[("permissions", "wingman")]),
        ("grants", by_key[("permissions", "grants")]),
        ("plugins", by_key[("extensions", "plugins")]),
    ]
    for c in agent_checks:
        rows.append((c["name"], c))
    label_w = max(len(lbl) for lbl, _ in rows)
    print("\n== after ==")
    for label, c in rows:
        msg = f"{c['detail']} — fix: {c['fix']}" if c["fix"] else c["detail"]
        print(f"  {c['level']:<4}  {label:<{label_w}}  {msg}")


def _swap_symlink(link_path: Path, target: str):
    """Point link_path at target atomically: build a temp link beside it, then os.replace.
    An unlink-then-symlink pair loses the old link if the second call fails."""
    tmp = link_path.with_name(f".{link_path.name}.agy-tmp-{os.getpid()}")
    try:
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        os.symlink(target, str(tmp))
        os.replace(str(tmp), str(link_path))
    except BaseException:
        try:
            if tmp.is_symlink():
                tmp.unlink()
        except OSError:
            pass
        raise


def _apply_install_plugin(profile: str = "default", changes: list = None):
    if changes is None:
        changes = []
    if profile not in WINGMAN_PROFILES:
        return False, changes, f"unknown wingman profile: {profile!r}"
    src = _wingman_source_dir()
    link_path = _plugins_dir() / "wingman"
    wdir = _wingman_dir()
    py_file = wdir / "python"
    if not link_path.is_symlink() and link_path.exists():
        return False, changes, f"{link_path} exists as a real file or directory"
    src_files = ("plugin.json", "hook.sh", "hook.py")
    for fname in src_files:
        if not (src / fname).is_file():
            return False, changes, f"missing wingman source file: {src / fname}"

    wdir.mkdir(parents=True, exist_ok=True)
    os.chmod(wdir, 0o700)
    py_existed = py_file.is_file() or py_file.is_symlink()
    old_py_bytes = py_file.read_bytes() if py_file.is_file() else None
    new_py_text = sys.executable + "\n"
    py_file.write_text(new_py_text, encoding="utf-8")
    os.chmod(py_file, 0o600)
    py_change = None
    if not py_existed:
        py_change = {"kind": "file-created", "path": str(py_file)}
        changes.append(py_change)
    elif old_py_bytes is not None and old_py_bytes != new_py_text.encode("utf-8"):
        # An interpreter path is not a secret, so the old one can live in the manifest.
        py_change = {
            "kind": "file-replaced",
            "path": str(py_file),
            "old_text": old_py_bytes.decode("utf-8", "replace"),
            "new_text": new_py_text,
        }
        changes.append(py_change)

    def _rollback_py():
        if not py_existed:
            try:
                py_file.unlink()
            except OSError:
                pass
        elif old_py_bytes is not None:
            py_file.write_bytes(old_py_bytes)
        if py_change is not None and py_change in changes:
            changes.remove(py_change)

    rev = _agy_git_rev()
    plugin_root = wdir / "plugin"
    plugin_root.mkdir(parents=True, exist_ok=True)
    os.chmod(plugin_root, 0o700)
    copy_dir = plugin_root / f"{rev}-{profile}"
    if link_path.is_symlink() and copy_dir.exists():
        try:
            same_as_live = _same_link_location(link_path.resolve(), copy_dir)
        except OSError:
            same_as_live = False
        if same_as_live:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            candidate = plugin_root / f"{rev}-{profile}-{stamp}"
            n = 0
            while candidate.exists() or candidate.is_symlink():
                n += 1
                candidate = plugin_root / f"{rev}-{profile}-{stamp}-{n}"
            copy_dir = candidate
    copy_existed = copy_dir.exists() or copy_dir.is_symlink()
    if copy_existed and (copy_dir.is_symlink() or not copy_dir.is_dir()):
        _rollback_py()
        return False, changes, f"{copy_dir} exists and is not a directory"

    managed_names = ("plugin.json", "hook.sh", "hook.py", "hooks.json", "install.json", "skills/agy/SKILL.md")
    old_copy_files = {}
    skills_dir_existed = (copy_dir / "skills").exists()
    skill_sub_existed = (copy_dir / "skills" / "agy").exists()
    dir_change = None
    if copy_existed:
        for fname in managed_names:
            fp = copy_dir / fname
            if fp.is_file() and not fp.is_symlink():
                old_copy_files[fname] = (fp.read_bytes(), stat.S_IMODE(fp.stat().st_mode))
            else:
                old_copy_files[fname] = None
    else:
        copy_dir.mkdir(mode=0o755)
        dir_change = {"kind": "dir-created", "path": str(copy_dir)}
        changes.append(dir_change)

    def _rollback_copy():
        if not copy_existed:
            shutil.rmtree(copy_dir, ignore_errors=True)
        else:
            for fname, saved in old_copy_files.items():
                fp = copy_dir / fname
                if saved is None:
                    try:
                        fp.unlink()
                    except OSError:
                        pass
                else:
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_bytes(saved[0])
                    os.chmod(fp, saved[1])
            if not skill_sub_existed:
                try:
                    sub = copy_dir / "skills" / "agy"
                    if sub.is_dir() and not any(sub.iterdir()):
                        sub.rmdir()
                except OSError:
                    pass
            if not skills_dir_existed:
                try:
                    sroot = copy_dir / "skills"
                    if sroot.is_dir() and not any(sroot.iterdir()):
                        sroot.rmdir()
                except OSError:
                    pass
        if dir_change is not None and dir_change in changes:
            changes.remove(dir_change)

    try:
        for fname in src_files:
            dst = copy_dir / fname
            shutil.copy2(str(src / fname), str(dst))
            if fname in ("hook.sh", "hook.py"):
                os.chmod(dst, 0o755)
            else:
                os.chmod(dst, 0o644)

        hooks_text = _wingman_hooks_text(profile, plugin_dir=copy_dir.resolve(), python_exe=sys.executable)
        hooks_path = copy_dir / "hooks.json"
        hooks_path.write_text(hooks_text, encoding="utf-8")
        os.chmod(hooks_path, 0o644)

        skill_src = _agy_skill_source()
        skill_dst = copy_dir / "skills" / "agy" / "SKILL.md"
        if skill_src.is_file():
            skill_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(skill_src), str(skill_dst))
            os.chmod(skill_dst, 0o644)
        elif skill_dst.is_file() and not skill_dst.is_symlink():
            skill_dst.unlink()

        sha_map = {
            fname: _file_sha256_or_none(copy_dir / fname)
            for fname in _WINGMAN_HASHED_FILES
        }
        daemon, _daemon_err = _probe_daemon_optional()
        daemon_version = str(daemon.version or "") if daemon is not None else ""
        install_meta = {
            "rev": rev,
            "profile": profile,
            "daemon_version": daemon_version,
            "installed_at": _now_iso(),
            "sha256": sha_map,
        }
        install_path = copy_dir / "install.json"
        install_path.write_text(json.dumps(install_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.chmod(install_path, 0o644)
    except (OSError, ValueError) as e:
        _rollback_copy()
        _rollback_py()
        return False, changes, f"failed to stage wingman copy: {e}"

    ok, err = _wingman_selftest(copy_dir, profile)
    if not ok:
        _rollback_copy()
        _rollback_py()
        return False, changes, err

    need_symlink = True
    old_target = None
    if link_path.is_symlink():
        old_target = os.readlink(link_path)
        try:
            if link_path.resolve() == copy_dir.resolve() and _wingman_link_managed_by_manifest(link_path):
                need_symlink = False
        except OSError:
            need_symlink = True
    if need_symlink:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        _swap_symlink(link_path, str(copy_dir))
        changes.append({"kind": "symlink", "path": str(link_path), "target": str(copy_dir), "old_target": old_target})
    _WINGMAN_SELFTEST_CACHE.clear()
    _WINGMAN_HEALTH_CACHE.clear()
    return True, changes, ""


def _apply_scoped_approvals(backups: list, backed_up: set, run_dir: Path, changes: list = None):
    if changes is None:
        changes = []
    cfg_path = _antigravity_config()
    data, allow, err = _read_config_grants(cfg_path)
    if err is not None:
        return False, changes, f"config unreadable ({err})"
    removed = [g for g in allow if g in FULL_PERM_GRANTS]
    if removed:
        _setup_backup_file(cfg_path, backups, backed_up, run_dir, move=False)
        kept = [g for g in allow if g not in FULL_PERM_GRANTS]
        data["userSettings"]["globalPermissionGrants"]["allow"] = kept
        _write_json_atomic(cfg_path, data, preserve_mode=True)
        changes.append({"kind": "grants-removed", "path": str(cfg_path), "grants": removed})
    cp = _consent_path()
    if cp.is_file():
        dest = _setup_backup_file(cp, backups, backed_up, run_dir, move=True)
        if dest is not None:
            changes.append({"kind": "file-moved", "path": str(cp), "to": str(dest)})
    return True, changes, ""


def _apply_disable_plugin(pname: str, backups: list, backed_up: set, run_dir: Path, changes: list = None):
    if changes is None:
        changes = []
    cfg_path = _antigravity_config()
    data, _allow, err = _read_config_grants(cfg_path)
    if err is not None or not isinstance(data, dict):
        return False, changes, f"config unreadable ({err})"
    plugins = data.get("plugins") if isinstance(data.get("plugins"), dict) else {}
    entry = plugins.get(pname) if isinstance(plugins.get(pname), dict) else None
    before = entry.get("enabled") if entry is not None else None
    if before is not True:
        return False, changes, f"plugins.{pname}.enabled is no longer true"
    _setup_backup_file(cfg_path, backups, backed_up, run_dir, move=False)
    data.setdefault("plugins", {}).setdefault(pname, {})["enabled"] = False
    _write_json_atomic(cfg_path, data, preserve_mode=True)
    changes.append({
        "kind": "plugin-enabled",
        "path": str(cfg_path),
        "plugin": pname,
        "before": before,
        "after": False,
    })
    return True, changes, ""


def _apply_teach_host(host: str, backups: list, backed_up: set, run_dir: Path, changes: list = None):
    if changes is None:
        changes = []
    host_map = {h: home_fn for h, _doc_name, _disp, home_fn in _SKILL_HOSTS}
    home_fn = host_map.get(host)
    if home_fn is None:
        return False, changes, f"unknown skill host: {host!r}"
    skill_src = _agy_skill_source()
    if not skill_src.is_file():
        return False, changes, f"agy skill source missing: {skill_src}"
    try:
        src_bytes = skill_src.read_bytes()
    except OSError as e:
        return False, changes, f"could not read skill source {skill_src}: {e}"
    home = home_fn()
    if not home.is_dir():
        return False, changes, f"host home does not exist: {home}"

    skills_dir = home / "skills"
    target = skills_dir / "agy"
    state, info = _inspect_skill_target(target, src_bytes)
    if state == "current":
        return True, changes, "skipped"
    if state == "refuse":
        return False, changes, info

    created_dirs = []
    previous = None
    skill_file = target / "SKILL.md"
    if state == "absent":
        try:
            if not skills_dir.exists():
                skills_dir.mkdir(mode=0o755)
                created_dirs.append(str(skills_dir))
            target.mkdir(mode=0o755)
            created_dirs.append(str(target))
            _write_bytes_atomic(skill_file, src_bytes, mode=0o644)
        except OSError as e:
            for raw_d in reversed(created_dirs):
                d = Path(raw_d)
                try:
                    if d.is_dir() and not d.is_symlink() and not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass
            return False, changes, f"failed to install {skill_file}: {e}"
    elif state == "symlink":
        previous = {"symlink": info}
        try:
            target.unlink()
        except OSError as e:
            return False, changes, f"failed to replace symlink {target} -> {info}: {e}"
        try:
            target.mkdir(mode=0o755)
            created_dirs.append(str(target))
            _write_bytes_atomic(skill_file, src_bytes, mode=0o644)
        except BaseException as e:
            # Never leave the host without its previous skill link (also on Ctrl-C):
            # put it back before failing.
            restore_err = None
            try:
                if skill_file.is_file() and not skill_file.is_symlink():
                    skill_file.unlink()
                if target.is_dir() and not target.is_symlink() and not any(target.iterdir()):
                    target.rmdir()
                if not target.exists() and not target.is_symlink():
                    os.symlink(info, str(target))
            except OSError as re:
                restore_err = re
            if restore_err is None and not target.is_symlink():
                restore_err = OSError(f"{target} still holds files; link not recreated")
            if not isinstance(e, OSError):
                raise
            if restore_err is not None:
                return False, changes, (
                    f"failed to install {skill_file}: {e}; "
                    f"failed to restore symlink {target} -> {info}: {restore_err}"
                )
            return False, changes, f"failed to install {skill_file} (restored symlink {target} -> {info}): {e}"
    elif state == "differs":
        try:
            old_bytes = skill_file.read_bytes()
            old_mode = stat.S_IMODE(skill_file.stat().st_mode)
        except OSError as e:
            return False, changes, f"failed to read {skill_file}: {e}"
        old_sha = hashlib.sha256(old_bytes).hexdigest()
        try:
            bak = _setup_backup_file(skill_file, backups, backed_up, run_dir, move=False)
        except OSError as e:
            return False, changes, f"failed to back up {skill_file}: {e}"
        if bak is None:
            return False, changes, f"failed to back up {skill_file}"
        previous = {"backup": str(bak), "sha256": old_sha, "mode": old_mode}
        try:
            _write_bytes_atomic(skill_file, src_bytes, mode=0o644)
        except OSError as e:
            return False, changes, f"failed to write {skill_file}: {e}"
    else:
        try:
            _write_bytes_atomic(skill_file, src_bytes, mode=0o644)
        except OSError as e:
            return False, changes, f"failed to write {skill_file}: {e}"

    _cleanup_skill_tmp_files(target)
    changes.append({
        "kind": "skill-installed",
        "host": host,
        "path": str(target),
        "sha256": hashlib.sha256(src_bytes).hexdigest(),
        "previous": previous,
        "created_dirs": created_dirs,
    })
    return True, changes, ""


def _prompt_paste_api_key():
    """Guide the user to paste a Gemini API key and validate it (one retry on invalid)."""
    print(f"Create a key at {_AISTUDIO_APIKEY_URL}")
    if sys.platform == "darwin":
        open_ans = _ask_yes_no("Open it in the browser? [y/N] ", default_yes=False)
        if open_ans is None:
            return None, "aborted"
        if open_ans:
            try:
                _run(["open", _AISTUDIO_APIKEY_URL], timeout=10)
            except (OSError, subprocess.SubprocessError):
                pass
    for attempt in range(2):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                raw = getpass.getpass("Paste the API key from AI Studio (input hidden, Enter to skip): ")
        except getpass.GetPassWarning:
            print("", file=sys.stderr)
            _warn("refusing to read API key when terminal cannot hide input")
            return None, "aborted"
        except (EOFError, KeyboardInterrupt):
            print("", file=sys.stderr)
            return None, "aborted"
        pasted = raw.strip()
        if not pasted:
            print("skipped (no key entered)")
            return None, "skipped"
        if not _is_valid_api_key_format(pasted):
            print("invalid key format (expected 20-200 letters, digits, '.', '_' or '-')")
            if attempt == 0:
                continue
            print("skipped (invalid key twice)")
            return None, "skipped"
        status = _validate_api_key(pasted)
        if status == "valid":
            return pasted, ""
        if status == "invalid":
            print("key rejected by Gemini API (invalid)")
        else:
            print("could not validate key (network or server error)")
        if attempt == 0:
            continue
        print("skipped (invalid key twice)")
        return None, "skipped"
    return None, "skipped"


def _apply_api_key(changes: list = None):
    if changes is None:
        changes = []
    scan_ans = _ask_yes_no("Look for an existing Gemini API key on this machine? [Y/n] ", default_yes=True)
    if scan_ans is None:
        return False, changes, "aborted"

    chosen_key = None
    if scan_ans:
        candidates = _discover_api_key_candidates()
        if not candidates:
            print("no existing Gemini API key candidates found")
        else:
            for c in candidates:
                c["status"] = _validate_api_key(c["key"])
            rank = {"valid": 0, "unknown": 1, "invalid": 2}
            ordered = sorted(candidates, key=lambda c: rank.get(c["status"], 3))
            src_w = max(len("source"), max(len(c["source"]) for c in ordered))
            print(f"  {'n':>2}  {'source':<{src_w}}  {'fingerprint':<11}  status")
            for idx, c in enumerate(ordered, 1):
                print(f"  {idx:>2}  {c['source']:<{src_w}}  {c['fingerprint']:<11}  {c['status']}")
            valid = [c for c in ordered if c["status"] == "valid"]
            if len(valid) == 1:
                c = valid[0]
                use_ans = _ask_yes_no(f"Use key {c['fingerprint']} from {c['source']}? [Y/n] ", default_yes=True)
                if use_ans is None:
                    return False, changes, "aborted"
                if not use_ans:
                    print("skipped")
                    return True, changes, "skipped"
                chosen_key = c["key"]
            elif len(valid) > 1:
                while True:
                    try:
                        choice = input(f"Which key? [1-{len(valid)}, Enter = 1, s = skip] ")
                    except (EOFError, KeyboardInterrupt):
                        print("", file=sys.stderr)
                        return False, changes, "aborted"
                    s = choice.strip().lower()
                    if not s:
                        chosen_key = valid[0]["key"]
                        break
                    if s in ("s", "skip"):
                        print("skipped")
                        return True, changes, "skipped"
                    if s.isdigit() and 1 <= int(s) <= len(valid):
                        chosen_key = valid[int(s) - 1]["key"]
                        break
                    print(f"enter 1-{len(valid)}, Enter for 1, or s to skip")

    if chosen_key is None:
        chosen_key, paste_err = _prompt_paste_api_key()
        if chosen_key is None:
            if paste_err == "skipped":
                return True, changes, "skipped"
            return False, changes, paste_err

    service = API_KEY_SERVICES[0]
    account = _api_account()
    # The account name goes into the same `security -i` command line as the key, so it
    # must not carry spaces, quotes or anything else that could split or extend it.
    if not _KEYCHAIN_ACCOUNT_SAFE_RE.fullmatch(account or ""):
        return False, changes, ("unsafe Keychain account name; set AGY_API_KEY_ACCOUNT to letters, "
                                "digits, '.', '_', '@' or '-'")
    fp = _key_fingerprint(chosen_key)
    try:
        r_cur = _run(["security", "find-generic-password", "-s", service, "-a", account, "-w"])
    except (OSError, subprocess.SubprocessError) as e:
        return False, changes, f"failed to inspect Keychain: {e}"
    if r_cur.returncode == 0:
        if r_cur.stdout.strip() == chosen_key:
            print(f"key {fp} already stored in Keychain ({service}/{account})")
            return True, changes, "skipped"
        replaced = True
    elif r_cur.returncode == 44:
        replaced = False
    else:
        return False, changes, f"failed to inspect Keychain (security exited with code {r_cur.returncode})"

    stdin_cmd = f"add-generic-password -U -s {service} -a {account} -w {chosen_key}\n"
    try:
        r_store = _run(["security", "-i"], input=stdin_cmd)
    except (OSError, subprocess.SubprocessError) as e:
        return False, changes, f"failed to store key in Keychain: {e}"
    if r_store.returncode != 0:
        return False, changes, f"security -i exited with code {r_store.returncode}"

    item_change = {
        "kind": "keychain-item",
        "service": service,
        "account": account,
        "replaced": replaced,
        "fingerprint": fp,
    }
    changes.append(item_change)

    readback = _api_key(required=False)
    if not readback or _key_fingerprint(readback) != fp:
        if not replaced:
            try:
                del_r = _run(["security", "delete-generic-password", "-s", service, "-a", account])
            except (OSError, subprocess.SubprocessError):
                del_r = None
            if del_r is not None and del_r.returncode == 0:
                if item_change in changes:
                    changes.remove(item_change)
                return False, changes, "stored key could not be verified from Keychain (deleted unverified item)"
        return False, changes, "stored key could not be verified from Keychain"

    print(f"stored key {fp} in Keychain ({service}/{account})")
    return True, changes, ""


def _save_setup_manifest(run_dir: Path, manifest_actions: list, backups: list, created: str):
    manifest = {
        "version": 1,
        "created": created,
        "agy_rev": _agy_git_rev(),
        "actions": manifest_actions,
        "backups": backups,
        "undone": None,
    }
    path = run_dir / "manifest.json"
    _write_json_atomic(path, manifest)
    return path


def _cmd_setup_apply(scoped: bool = False):
    _require_human_terminal("agy setup --apply")
    actions, notes, refusals = _setup_plan(scoped=scoped)
    _render_setup_plan(actions, notes, refusals)
    if not actions:
        _print_setup_after_summary()
        return

    run_dir = None
    manifest_actions = []
    backups = []
    backed_up = set()
    had_error = False
    created = _now_iso()
    total = len(actions)

    for idx, act in enumerate(actions, 1):
        if act["kind"] == "scoped-approvals":
            if not (_wingman_healthy() and _wingman_state().get("profile") == "scoped"):
                print(f"\n[{idx}/{total}] skipping scoped-approvals (wingman scoped profile is not healthy)")
                manifest_actions.append({"id": act["id"], "title": act["title"], "applied": False, "changes": []})
                continue
        if act.get("prompt_notes"):
            print()
            for pn in act["prompt_notes"]:
                print(f"  * {pn}")
        elif act["kind"] == "disable-broken-plugins":
            print(f"\n  * {act['why']}")
        suffix = "[Y/n]" if act["default_yes"] else "[y/N]"
        ans = _ask_yes_no(f"[{idx}/{total}] {act['title']}? {suffix} ", act["default_yes"])
        if ans is None:
            print("\naborted; stopping further actions", file=sys.stderr)
            had_error = True
            break
        if not ans:
            manifest_actions.append({"id": act["id"], "title": act["title"], "applied": False, "changes": []})
            continue

        if run_dir is None:
            run_dir = _create_setup_run_dir()
        changes = []
        try:
            if act["kind"] == "install-plugin":
                ok, _ch, err = _apply_install_plugin(profile=act.get("profile") or "default", changes=changes)
            elif act["kind"] == "scoped-approvals":
                ok, _ch, err = _apply_scoped_approvals(backups, backed_up, run_dir, changes=changes)
            elif act["kind"] == "disable-broken-plugins":
                ok, _ch, err = _apply_disable_plugin(act["plugin"], backups, backed_up, run_dir, changes=changes)
            elif act["kind"] == "skill-installed":
                ok, _ch, err = _apply_teach_host(act["host"], backups, backed_up, run_dir, changes=changes)
            elif act["kind"] == "api-key":
                ok, _ch, err = _apply_api_key(changes=changes)
            else:
                ok, _ch, err = False, [], f"unknown action kind: {act['kind']}"
        except BaseException:
            if changes:
                manifest_actions.append({"id": act["id"], "title": act["title"], "applied": True, "changes": changes})
                _save_setup_manifest(run_dir, manifest_actions, backups, created)
            elif backups:
                _save_setup_manifest(run_dir, manifest_actions, backups, created)
            raise

        if not ok:
            print(f"agy: {act['id']} aborted: {err}", file=sys.stderr)
            manifest_actions.append({
                "id": act["id"],
                "title": act["title"],
                "applied": bool(changes),
                "changes": changes,
            })
            had_error = True
        elif err == "skipped":
            manifest_actions.append({"id": act["id"], "title": act["title"], "applied": False, "changes": []})
        else:
            manifest_actions.append({"id": act["id"], "title": act["title"], "applied": True, "changes": changes})
        # Saved after every action: a crash mid-run must still leave an undoable record.
        _save_setup_manifest(run_dir, manifest_actions, backups, created)

    if manifest_actions:
        if run_dir is None:
            run_dir = _create_setup_run_dir()
        manifest_path = _save_setup_manifest(run_dir, manifest_actions, backups, created)
        print(f"\nmanifest: {manifest_path}")
    _print_setup_after_summary()
    if had_error:
        sys.exit(EXIT_ERR)


def _find_latest_undoable_manifest():
    sdir = _setup_dir()
    if not sdir.is_dir():
        return None, None
    for d in sorted(sdir.iterdir(), key=lambda p: p.name, reverse=True):
        if not d.is_dir():
            continue
        mf = d / "manifest.json"
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("undone") is not None:
            continue
        actions = data.get("actions") or []
        if any(isinstance(a, dict) and a.get("applied") for a in actions):
            return mf, data
    return None, None


def _norm_no_follow(raw_path):
    if not isinstance(raw_path, str) or not raw_path:
        return None
    p = Path(raw_path).expanduser()
    if not p.is_absolute() or p.name in ("", ".", ".."):
        return None
    try:
        return p.parent.resolve() / p.name
    except OSError:
        return None


def _is_expected_under(raw_path, parent_dir: Path) -> bool:
    np = _norm_no_follow(raw_path)
    if np is None:
        return False
    try:
        rp = parent_dir.expanduser().resolve()
        return np != rp and np.is_relative_to(rp)
    except (OSError, ValueError):
        return False


def _is_expected_file(raw_path, expected: Path) -> bool:
    np = _norm_no_follow(raw_path)
    ne = _norm_no_follow(str(expected))
    return np is not None and ne is not None and np == ne


def _describe_undo_change(ch: dict) -> str:
    kind = ch.get("kind")
    if kind == "symlink":
        old_t = ch.get("old_target")
        if old_t:
            return f"restore symlink {ch.get('path')} -> {old_t}"
        return f"remove symlink {ch.get('path')}"
    if kind == "file-created":
        return f"remove file {ch.get('path')}"
    if kind == "dir-created":
        return f"remove directory {ch.get('path')}"
    if kind == "grants-removed":
        grants = ch.get("grants") or []
        return f"re-add grants to {ch.get('path')}: {', '.join(str(g) for g in grants)}"
    if kind == "file-replaced":
        return f"restore previous contents of {ch.get('path')}"
    if kind == "file-moved":
        return f"restore {ch.get('path')} from {ch.get('to')}"
    if kind == "plugin-enabled":
        return f"set plugins.{ch.get('plugin')}.enabled = {json.dumps(ch.get('before'))} in {ch.get('path')}"
    if kind == "skill-installed":
        host = ch.get("host") or "?"
        path = ch.get("path") or ""
        prev = ch.get("previous")
        if isinstance(prev, dict) and prev.get("symlink"):
            return f"restore {host} skill symlink {path} -> {prev.get('symlink')}"
        if isinstance(prev, dict) and prev.get("backup"):
            return f"restore previous {host} SKILL.md at {path}"
        return f"remove {host} skill at {path}"
    if kind == "keychain-item":
        svc = ch.get("service")
        acct = ch.get("account")
        if ch.get("replaced"):
            return f"leave Keychain item {svc} (account {acct}) as is (replaced previous value)"
        return f"delete Keychain item {svc} (account {acct}, fingerprint {ch.get('fingerprint') or '?'})"
    return f"{kind}: {ch.get('path') or ''}"


def _undo_change(ch: dict):
    if not isinstance(ch, dict):
        print("  refusing invalid manifest change entry")
        return
    kind = ch.get("kind")
    if kind == "symlink":
        raw_p = ch.get("path")
        if not _is_expected_under(raw_p, _plugins_dir()):
            print(f"  refusing unsafe symlink path in manifest: {raw_p!r}; left as is")
            return
        p = Path(raw_p)
        target = str(ch.get("target") or "")
        old_target = ch.get("old_target")
        same = False
        if p.is_symlink():
            try:
                same = os.readlink(p) == target or p.resolve() == Path(target).resolve()
            except OSError:
                same = os.readlink(p) == target
        if same:
            if old_target:
                _swap_symlink(p, str(old_target))
                print(f"  restored symlink {p} -> {old_target}")
            else:
                p.unlink()
                print(f"  removed symlink {p}")
        else:
            print(f"  {p}: changed since setup; left as is")
    elif kind == "file-created":
        raw_p = ch.get("path")
        if not _is_expected_under(raw_p, _wingman_dir()):
            print(f"  refusing unsafe file path in manifest: {raw_p!r}; left as is")
            return
        p = Path(raw_p)
        if p.is_file() or p.is_symlink():
            p.unlink()
            print(f"  removed {p}")
        else:
            print(f"  {p}: already absent")
    elif kind == "dir-created":
        raw_p = ch.get("path")
        if not _is_expected_under(raw_p, _wingman_dir()):
            print(f"  refusing unsafe dir path in manifest: {raw_p!r}; left as is")
            return
        p = Path(raw_p)
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
            print(f"  removed {p}")
        else:
            print(f"  {p}: already absent")
    elif kind == "grants-removed":
        raw_p = ch.get("path")
        if not _is_expected_file(raw_p, _antigravity_config()):
            print(f"  refusing unsafe config path in manifest: {raw_p!r}; left as is")
            return
        grants = ch.get("grants")
        if not isinstance(grants, list) or not all(isinstance(g, str) and g in FULL_PERM_GRANTS for g in grants):
            print("  refusing invalid grants in manifest; left as is")
            return
        p = Path(raw_p)
        if not p.is_file():
            print(f"  {p}: missing; left as is")
            return
        data, allow, err = _read_config_grants(p)
        if err is not None:
            print(f"  {p}: unreadable ({err}); left as is")
            return
        to_add = [g for g in grants if g not in allow]
        if to_add:
            target = (data.setdefault("userSettings", {})
                          .setdefault("globalPermissionGrants", {})
                          .setdefault("allow", []))
            target.extend(to_add)
            _write_json_atomic(p, data, preserve_mode=True)
            print(f"  re-added grants to {p}: {', '.join(to_add)}")
        else:
            print(f"  {p}: grants already present")
    elif kind == "file-replaced":
        raw_p = ch.get("path")
        if not _is_expected_under(raw_p, _wingman_dir()):
            print(f"  refusing unsafe file path in manifest: {raw_p!r}; left as is")
            return
        p = Path(raw_p)
        try:
            cur = p.read_text(encoding="utf-8") if p.is_file() else None
        except OSError:
            cur = None
        if cur == ch.get("new_text"):
            p.write_text(str(ch.get("old_text") or ""), encoding="utf-8")
            print(f"  restored previous {p}")
        else:
            print(f"  {p}: changed since setup; left as is")
    elif kind == "file-moved":
        raw_p = ch.get("path")
        raw_to = ch.get("to")
        if not _is_expected_file(raw_p, _consent_path()) or not _is_expected_under(raw_to, _setup_dir()):
            print(f"  refusing unsafe file-moved paths in manifest: {raw_p!r} <- {raw_to!r}; left as is")
            return
        p = Path(raw_p)
        bak = Path(raw_to)
        if p.exists() or p.is_symlink():
            print(f"  {p}: changed since setup; left as is")
        elif not bak.is_file():
            print(f"  {bak}: backup missing; cannot restore {p}")
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(bak), str(p))
            os.chmod(p, 0o600)
            print(f"  restored {p}")
    elif kind == "plugin-enabled":
        raw_p = ch.get("path")
        if not _is_expected_file(raw_p, _antigravity_config()):
            print(f"  refusing unsafe config path in manifest: {raw_p!r}; left as is")
            return
        p = Path(raw_p)
        pname = str(ch.get("plugin") or "")
        before = ch.get("before")
        after = ch.get("after")
        if not pname or not p.is_file():
            print(f"  {p}: missing; left as is")
            return
        data, _allow, err = _read_config_grants(p)
        if err is not None or not isinstance(data, dict):
            print(f"  {p}: unreadable ({err}); left as is")
            return
        plugins = data.get("plugins") if isinstance(data.get("plugins"), dict) else {}
        entry = plugins.get(pname) if isinstance(plugins.get(pname), dict) else None
        cur = entry.get("enabled") if entry is not None else None
        if cur is after:
            entry["enabled"] = before
            _write_json_atomic(p, data, preserve_mode=True)
            print(f"  restored plugins.{pname}.enabled = {json.dumps(before)}")
        else:
            print(f"  plugins.{pname}.enabled: changed since setup; left as is")
    elif kind == "keychain-item":
        svc = str(ch.get("service") or "")
        account = str(ch.get("account") or "")
        if svc not in API_KEY_SERVICES:
            print(f"  refusing untrusted Keychain service in manifest: {svc!r}; left as is")
            return
        if ch.get("replaced"):
            print("  the previous Keychain value cannot be restored (setup never stores secrets); left as is")
            return
        if not account or not _KEYCHAIN_ACCOUNT_SAFE_RE.fullmatch(account):
            print("  keychain-item: incomplete or unsafe account in manifest entry; left as is")
            return
        expected_fp = ch.get("fingerprint")
        if not isinstance(expected_fp, str) or len(expected_fp) != 8:
            print(f"  Keychain {svc} (account {account}): missing fingerprint in manifest; left as is")
            return
        try:
            check = _run(["security", "find-generic-password", "-s", svc, "-a", account, "-w"])
        except (OSError, subprocess.SubprocessError) as e:
            print(f"  Keychain {svc} (account {account}): check failed ({e}); left as is")
            return
        if check.returncode == 44:
            print(f"  Keychain {svc} (account {account}): already absent")
            return
        if check.returncode != 0:
            print(f"  Keychain {svc} (account {account}): check failed (rc={check.returncode}); left as is")
            return
        if _key_fingerprint(check.stdout.strip()) != expected_fp:
            print(f"  Keychain {svc} (account {account}): value changed since setup; left as is")
            return
        try:
            del_r = _run(["security", "delete-generic-password", "-s", svc, "-a", account])
        except (OSError, subprocess.SubprocessError) as e:
            print(f"  Keychain {svc} (account {account}): delete failed ({e})")
            return
        if del_r.returncode == 0:
            print(f"  deleted Keychain item {svc} (account {account})")
        else:
            print(f"  could not delete Keychain item {svc} (account {account}): {del_r.stderr.strip() or 'error'}")
    elif kind == "skill-installed":
        host = ch.get("host")
        host_map = {h: home_fn for h, _doc_name, _disp, home_fn in _SKILL_HOSTS}
        if host not in host_map:
            print(f"  refusing unknown host in manifest: {host!r}; left as is")
            return
        expected_home = host_map[host]()
        expected_skills = expected_home / "skills"
        expected_target = expected_skills / "agy"
        raw_p = ch.get("path")
        if not _is_expected_file(raw_p, expected_target):
            print(f"  refusing unsafe skill path in manifest: {raw_p!r}; left as is")
            return
        created_dirs = ch.get("created_dirs")
        if created_dirs is None:
            created_dirs = []
        if not isinstance(created_dirs, list) or not all(
            isinstance(d, str) and (_is_expected_file(d, expected_target) or _is_expected_file(d, expected_skills))
            for d in created_dirs
        ):
            print("  refusing unsafe created_dirs in manifest; left as is")
            return
        prev = ch.get("previous")
        if prev is not None:
            if not isinstance(prev, dict):
                print("  refusing invalid previous in manifest; left as is")
                return
            if "backup" in prev:
                if not _is_expected_under(prev.get("backup"), _setup_dir()):
                    print(f"  refusing unsafe skill backup path in manifest: {prev.get('backup')!r}; left as is")
                    return
                if not isinstance(prev.get("sha256"), str) or not prev.get("sha256"):
                    print("  refusing skill backup entry without sha256; left as is")
                    return
            elif "symlink" in prev:
                if not isinstance(prev.get("symlink"), str) or not prev.get("symlink"):
                    print("  refusing invalid symlink target in manifest; left as is")
                    return
            else:
                print("  refusing invalid previous in manifest; left as is")
                return
        expected_sha = ch.get("sha256")
        if not isinstance(expected_sha, str) or not expected_sha:
            print("  refusing skill-installed entry without sha256; left as is")
            return

        target = expected_target
        skill_file = target / "SKILL.md"
        if target.is_symlink() or not target.is_dir() or skill_file.is_symlink() or not skill_file.is_file():
            print(f"  {skill_file}: changed since setup; left as is")
            return
        try:
            cur_sha = hashlib.sha256(skill_file.read_bytes()).hexdigest()
        except OSError:
            print(f"  {skill_file}: changed since setup; left as is")
            return
        if cur_sha != expected_sha:
            print(f"  {skill_file}: changed since setup; left as is")
            return

        if prev is None:
            skill_file.unlink()
            print(f"  removed {skill_file}")
            for raw_d in reversed(created_dirs):
                d = Path(raw_d)
                if d.is_dir() and not d.is_symlink():
                    try:
                        if not any(d.iterdir()):
                            d.rmdir()
                    except OSError:
                        pass
        elif "symlink" in prev:
            old_target = prev["symlink"]
            try:
                others = [
                    e for e in target.iterdir()
                    if e.name != "SKILL.md" and not _is_ignorable_skill_entry(e)
                ]
            except OSError:
                print(f"  {target}: changed since setup; left as is")
                return
            if others:
                print(f"  {target}: changed since setup; left as is")
                return
            aside = target.parent / f".{target.name}.agy-undo-{os.getpid()}"
            n = 0
            while aside.exists() or aside.is_symlink():
                n += 1
                aside = target.parent / f".{target.name}.agy-undo-{os.getpid()}-{n}"
            try:
                os.rename(str(target), str(aside))
            except OSError as e:
                print(f"  {target}: cannot replace directory ({e}); left as is")
                return
            try:
                os.symlink(old_target, str(target))
            except OSError as e:
                try:
                    os.rename(str(aside), str(target))
                except OSError as re:
                    print(f"  {target}: failed to restore symlink ({e}) and could not move back {aside} ({re})")
                    return
                print(f"  {target}: failed to restore symlink -> {old_target} ({e}); restored directory")
                return
            shutil.rmtree(aside, ignore_errors=True)
            print(f"  restored symlink {target} -> {old_target}")
        elif "backup" in prev:
            bak = Path(prev["backup"])
            if bak.is_symlink() or not bak.is_file():
                print(f"  {bak}: backup missing; cannot restore {skill_file}")
                return
            try:
                bak_bytes = bak.read_bytes()
            except OSError as e:
                print(f"  {bak}: unreadable backup ({e}); cannot restore {skill_file}")
                return
            bak_sha = prev.get("sha256")
            if isinstance(bak_sha, str) and bak_sha:
                if hashlib.sha256(bak_bytes).hexdigest() != bak_sha:
                    print(f"  {bak}: backup changed; left as is")
                    return
            raw_mode = prev.get("mode", 0o644)
            restore_mode = raw_mode if isinstance(raw_mode, int) and 0 <= raw_mode <= 0o777 else 0o644
            _write_bytes_atomic(skill_file, bak_bytes, mode=restore_mode)
            print(f"  restored {skill_file}")
    else:
        print(f"  unknown change kind {kind!r}; left as is")


def _cmd_setup_undo():
    _require_human_terminal("agy setup --undo")
    mf, data = _find_latest_undoable_manifest()
    if mf is None or data is None:
        print("nothing to undo")
        return
    applied = [a for a in (data.get("actions") or []) if isinstance(a, dict) and a.get("applied")]
    print(f"== agy setup --undo ({mf}) ==")
    print(f"created: {data.get('created', '?')} (agy rev {data.get('agy_rev', '?')})")
    for act in reversed(applied):
        print(f"  revert: {act.get('title') or act.get('id')}")
        for ch in reversed(act.get("changes") or []):
            if isinstance(ch, dict):
                print(f"    - {_describe_undo_change(ch)}")
    backups = data.get("backups") or []
    if backups:
        print("backups retained on disk for manual recovery:")
        for b in backups:
            print(f"  {b.get('backup')} (sha256 {str(b.get('sha256_before') or '')[:12]}...)")
    ans = _ask_yes_no("Revert these changes? [y/N] ", default_yes=False)
    if not ans:
        print("aborted; no changes made")
        return
    for act in reversed(applied):
        for ch in reversed(act.get("changes") or []):
            _undo_change(ch)
    _WINGMAN_SELFTEST_CACHE.clear()
    _WINGMAN_HEALTH_CACHE.clear()
    data["undone"] = _now_iso()
    _write_json_atomic(mf, data)
    print(f"marked undone: {mf}")
    if backups:
        print("backups kept at:")
        for b in backups:
            print(f"  {b.get('backup')}")


def cmd_setup(args):
    scoped = bool(getattr(args, "scoped", False))
    if getattr(args, "undo", False):
        if scoped:
            die("--scoped cannot be combined with --undo")
        return _cmd_setup_undo()
    if getattr(args, "apply", False):
        return _cmd_setup_apply(scoped=scoped)
    actions, notes, refusals = _setup_plan(scoped=scoped)
    _render_setup_plan(actions, notes, refusals)


# --------------------------------------------------------------------------- main

def main():
    _check_python_version()
    p = argparse.ArgumentParser(
        prog="agy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="A command-line bridge to Google Antigravity (autonomous agents on your "
                    "plan) and the Gemini API (one-shot inference).",
        epilog=(
            "exit codes:\n"
            f"  {EXIT_OK}  ok\n"
            f"  {EXIT_ERR}  error (bad arguments, app error, unknown/unverified catalog)\n"
            f"  {EXIT_NO_DAEMON}  daemon unreachable\n"
            f"  {EXIT_AUTH}  authentication / CSRF token error\n"
            f"  {EXIT_MODEL_MISMATCH}  model mismatch (dispatched, but ran a different model)\n"
            f"  {EXIT_UNVERIFIED}  dispatched, but the model that ran could not be verified"
        ))
    p.add_argument("--version", action="version", version=f"agy {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="daemon health, proven gRPC port, m1nd bridge")
    pls = sub.add_parser("ls", help="list conversations (tolerates legacy .pb)")
    pls.add_argument("--json", action="store_true", help="print machine-readable JSON")

    ps = sub.add_parser("show", help="metadata + brain artifacts + last steps")
    ps.add_argument("conversation", help="conversation id or unique prefix")
    ps.add_argument("--steps", type=int, default=10, help="how many recent steps (default 10)")
    ps.add_argument("--json", action="store_true", help="print machine-readable JSON")

    pt = sub.add_parser("tail", help="render transcript.jsonl")
    pt.add_argument("conversation", help="conversation id or unique prefix")
    pt.add_argument("-n", "--lines", type=int, default=20, help="lines from the end (default 20)")
    pt.add_argument("-f", "--follow", action="store_true", help="keep following the transcript")
    pt.add_argument("--full", action="store_true", help="use transcript_full.jsonl")

    pn = sub.add_parser("new", help="dispatch a NEW Antigravity agent (spends Gemini quota)")
    pn.add_argument("--model", default="flash_lite",
                    help="an exact model id from `agy models` (e.g. gemini-4-argon-high), "
                         "validated against the live catalog before dispatch; a tier "
                         "(flash_lite, flash, pro) is accepted with a warning naming what "
                         "it really runs")
    pn.add_argument("--allow-fallback", action="store_true",
                    help="dispatch even if --model is not in the live catalog (the app "
                         "then silently runs the flash tier)")
    pn.add_argument("--verify-timeout", type=float, default=60, metavar="SECS",
                    help="how long to wait for the first model report after dispatch (default 60)")
    pn.add_argument("--no-verify", action="store_true",
                    help="skip the post-dispatch check of the model that actually ran")
    pn.add_argument("--title", default="")
    pn.add_argument("--project", default="", help="workspace projectId (UUID); overrides everything")
    pn.add_argument("--workspace", default="", help="workspace path to resolve the projectId from")
    pn.add_argument("--here", action="store_true",
                    help="dispatch in the cwd's workspace instead of the clean sandbox (the default is always the clean sandbox)")
    pn.add_argument("--keep", action="store_true",
                    help="mark the new conversation as kept in the ledger so gc will not delete it")
    pn.add_argument("--max-invocations", type=int, default=None, metavar="N",
                    help="cap model calls for this conversation via the wingman hook")
    pn.add_argument("--yes", action="store_true", help="required: confirms quota spend")
    pn.add_argument("prompt")

    pq = sub.add_parser("quota", help="how much of the Antigravity plan is left (per group/window)",
                        description="Read the live plan quota from the Antigravity session: "
                                    "remaining percentage and time to reset for every group "
                                    "and window. Read-only, spends nothing.")
    pq.add_argument("--raw", action="store_true", help="print the RPC's raw JSON")

    pm = sub.add_parser("send", help="send a message to a running agent (spends quota)")
    pm.add_argument("--title", default="")
    pm.add_argument("--yes", action="store_true", help="required: confirms quota spend")
    pm.add_argument("--verify-timeout", type=float, default=60, metavar="SECS",
                    help="how long to wait for the reply's model report (default 60)")
    pm.add_argument("--no-verify", action="store_true",
                    help="skip the check of the model that answers")
    pm.add_argument("recipient", help="recipient conversation/agent id")
    pm.add_argument("content")

    # --- direct Gemini API lane (no daemon, no agent, no workspace) ---
    pa = sub.add_parser("ask", help="one-shot inference through the Gemini API")
    pa.add_argument("prompt", nargs="?", help="prompt; omitted or '-' reads stdin")
    pa.add_argument("-m", "--model", default="gemini-3.6-flash")
    pa.add_argument("--stream", action="store_true", help="print tokens as they arrive (SSE)")
    pa.add_argument("--search", action="store_true", help="ground on Google Search (queries -> stderr)")
    pa.add_argument("--json", metavar="SCHEMA", default="",
                    help="structured output: path to a JSON schema file, or '-' for stdin")
    pa.add_argument("--exec", action="store_true", help="let the model run code (output is rendered)")
    pa.add_argument("--url", action="store_true", help="let the model fetch URLs in the prompt")
    pa.add_argument("--file", action="append", default=[], metavar="PATH",
                    help="attach a file to the prompt (PDF, image, audio, video); repeatable. "
                         "It is uploaded to Google's Files API, which KEEPS IT FOR 48h — "
                         "weigh that before sending a sensitive document")
    pa.add_argument("--system", default="", help="system instruction")
    pa.add_argument("--max-tokens", type=int, default=API_MAX_TOKENS,
                    help=f"output budget, THINKING INCLUDED (default {API_MAX_TOKENS})")
    pa.add_argument("--raw", action="store_true", help="print the API's raw JSON")

    pi = sub.add_parser("img", help="generate an image")
    pi.add_argument("prompt", nargs="?", help="prompt; omitted or '-' reads stdin")
    pi.add_argument("-m", "--model", default="nano-banana-pro-preview")
    pi.add_argument("-o", "--out", required=True, help="output path (extension follows the real mimeType)")

    pts = sub.add_parser("tts", help="speak a text (writes a real WAV, not raw PCM)")
    pts.add_argument("text", nargs="?", help="text; omitted or '-' reads stdin")
    pts.add_argument("-m", "--model", default="gemini-3.1-flash-tts-preview")
    pts.add_argument("--voice", default="Kore")
    pts.add_argument("-o", "--out", required=True)

    pe = sub.add_parser("embed", help="embed a text (vector on stdout, dims on stderr)")
    pe.add_argument("text", nargs="?", help="text; omitted or '-' reads stdin")
    pe.add_argument("-m", "--model", default="gemini-embedding-2")
    pe.add_argument("--json", action="store_true", help="print the API's raw JSON instead")

    pv = sub.add_parser("video", help="generate a video with Veo (REAL MONEY; reply shape not proven e2e)",
                        description="Generate a video with Veo. Costs REAL MONEY per clip, hence --yes. "
                                    "NOT PROVEN END-TO-END: the submit/poll flow follows the documented "
                                    "contract, but no clip was ever generated to observe the reply shape.")
    pv.add_argument("prompt", nargs="?", help="prompt; omitted or '-' reads stdin")
    pv.add_argument("-m", "--model", default="veo-3.1-fast-generate-preview")
    pv.add_argument("-o", "--out", default="video.mp4", help="output path (default video.mp4)")
    pv.add_argument("--wait", action="store_true", help=f"poll the operation until done (max {VIDEO_WAIT}s)")
    pv.add_argument("--op", default="", help="resume polling an operation instead of starting a new one")
    pv.add_argument("--yes", action="store_true", help="required: confirms real spend")

    pmo = sub.add_parser("models", help="live Antigravity model catalog: exact --model ids, labels, quota",
                         description="List the models the live Antigravity daemon offers: the exact "
                                     "id to pass to `agy new --model`, its label and its quota. "
                                     "Read-only, spends nothing. --api lists the Gemini API models instead.")
    pmo.add_argument("--filter", default="", help="substring of the id/name or label")
    pmo.add_argument("--all", action="store_true", help="also list catalog ids outside the agent picker")
    pmo.add_argument("--raw", action="store_true", help="print the catalog RPCs' raw JSON")
    pmo.add_argument("--json", action="store_true", help="print machine-readable JSON")
    pmo.add_argument("--api", action="store_true",
                     help="the old listing: Gemini API models with token limits and methods")

    pl = sub.add_parser("ledger", help="list, adopt, reconcile, keep, or unkeep agy-managed conversations")
    pl.add_argument("--json", action="store_true", help="print machine-readable JSON")
    pl_sub = pl.add_subparsers(dest="ledger_cmd")
    pla = pl_sub.add_parser("adopt", help="adopt existing conversation id(s) into the ledger")
    pla.add_argument("ids", nargs="+", help="conversation id(s) or unique prefix(es)")
    pla.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print machine-readable JSON")
    plr = pl_sub.add_parser("reconcile", help="mark ledger entries already gone from daemon and brain/ as deleted")
    plr.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print machine-readable JSON")
    plk = pl_sub.add_parser("keep", help="mark ledger conversation(s) as kept so gc will not delete them")
    plk.add_argument("ids", nargs="+", help="conversation id(s) or unique prefix(es) (min 8 chars)")
    plk.add_argument("--reason", default="", help="optional reason for keeping")
    plk.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print machine-readable JSON")
    plu = pl_sub.add_parser("unkeep", help="remove the kept flag from ledger conversation(s)")
    plu.add_argument("ids", nargs="+", help="conversation id(s) or unique prefix(es) (min 8 chars)")
    plu.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print machine-readable JSON")

    pgr = sub.add_parser("grants", help="inspect or manage Antigravity wildcard permission grants")
    pgr_sub = pgr.add_subparsers(dest="grants_cmd")
    pgr_sub.add_parser("status", help="show consent status and which of the 6 wildcard grants are present")
    pgr_sub.add_parser("enable", help="interactive opt-in: record consent, back up config.json, add wildcard grants")
    pgr_sub.add_parser("disable", help="revoke consent, back up config.json, remove agy's wildcard grants")

    pg = sub.add_parser("gc", help="prune old IDLE ledger conversations (dry run by default)")
    pg.add_argument("--older-than", default="3d", metavar="AGE",
                    help="minimum age since lastModifiedTime, e.g. 12h or 3d (default 3d)")
    pg.add_argument("--confirm-timeout", type=float, default=20, metavar="SECS",
                    help="how long to wait for SearchConversations to drop a deleted id (default 20)")
    pg.add_argument("--yes", action="store_true",
                    help="actually delete candidates via the daemon")

    pdo = sub.add_parser("doctor", help="read-only diagnosis of agy and Antigravity daemon health")
    pdo.add_argument("--json", action="store_true", help="print machine-readable JSON")

    pset = sub.add_parser("setup", help="configure Antigravity for agy (plan only by default)")
    pset_grp = pset.add_mutually_exclusive_group()
    pset_grp.add_argument("--apply", action="store_true", help="interactively apply setup actions in a terminal")
    pset_grp.add_argument("--undo", action="store_true", help="interactively revert the most recent setup run")
    pset.add_argument("--scoped", action="store_true",
                      help="experimental: enable PreToolUse scoped approvals and offer wildcard grant removal")

    args = p.parse_args()
    {"status": cmd_status, "ls": cmd_ls, "show": cmd_show, "quota": cmd_quota,
     "tail": cmd_tail, "new": cmd_new, "send": cmd_send,
     "ask": cmd_ask, "img": cmd_img, "tts": cmd_tts, "embed": cmd_embed,
     "video": cmd_video, "models": cmd_models, "ledger": cmd_ledger,
     "grants": cmd_grants, "gc": cmd_gc, "doctor": cmd_doctor,
     "setup": cmd_setup}[args.cmd](args)


if __name__ == "__main__":
    main()
