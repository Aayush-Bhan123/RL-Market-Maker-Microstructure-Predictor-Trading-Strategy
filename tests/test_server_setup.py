"""Running the bot on a server: the timers, the updater and the alerts to your phone."""

import ast
import os
import pty
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.live import notify

REPO = Path(__file__).resolve().parents[1]
SERVER = REPO / "deploy" / "server"
UNITS = sorted((SERVER / "systemd").iterdir())


@pytest.mark.parametrize("script", ["setup.sh", "bot", "update.sh"])
def test_the_script_is_valid_and_executable(script):
    subprocess.run(["bash", "-n", str(SERVER / script)], check=True)
    assert os.access(SERVER / script, os.X_OK)


@pytest.mark.parametrize("unit", [u for u in UNITS if u.suffix == ".service"], ids=lambda u: u.name)
def test_every_service_runs_a_file_that_exists_as_the_bot_user(unit):
    text = unit.read_text()
    assert "\nUser=bot\n" in text
    assert "\nWorkingDirectory=/home/bot/trading-bot\n" in text
    script = re.search(
        r"^ExecStart=(?:/bin/bash|\S+/\.venv/bin/python) (\S+\.(?:sh|py))\b", text, re.M
    )
    if script:
        assert (REPO / script[1]).is_file()
    else:
        assert "from src.live.notify import notify" in text


def test_every_timer_has_its_service_and_the_update_comes_before_the_session():
    timers = {u.stem: u.read_text() for u in UNITS if u.suffix == ".timer"}
    assert set(timers) == {"trading-bot", "trading-bot-scan", "trading-bot-update"}
    assert all((SERVER / "systemd" / f"{name}.service").exists() for name in timers)
    when = {n: re.search(r"^OnCalendar=(.+)$", t, re.M)[1] for n, t in timers.items()}
    assert all(w.endswith(" America/New_York") for w in when.values())
    assert when["trading-bot-update"] < when["trading-bot"] < "Mon..Fri 09:00"


# ---------------------------------------------------------------- the update's own tests
# The packages in deploy/server/requirements.txt, by the names they are imported under.
ON_THE_SERVER = {
    "gymnasium", "matplotlib", "numpy", "pandas", "pytest", "reportlab", "scipy", "sklearn",
    "stable_baselines3", "statsmodels", "torch", "xgboost",
}  # fmt: skip


def imports_at_the_top(path):
    """Dotted names a file imports as soon as it is loaded, up to any pytest.importorskip"""
    for node in ast.parse(path.read_text()).body:
        if "importorskip(" in ast.unparse(node):
            return
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = list(path.relative_to(REPO).parts[: -node.level]) if node.level else []
            base = ".".join(package + ([node.module] if node.module else []))
            yield from (f"{base}.{alias.name}" for alias in node.names)


def our_files(name, near):
    """The repo's files that importing `name` runs; none if it is not one of ours"""
    parts = name.split(".")
    found = []
    for end in range(1, len(parts) + 1):
        module = REPO.joinpath(*parts[:end])
        found += [f for f in (module.with_suffix(".py"), module / "__init__.py") if f.is_file()]
    if found or (REPO / parts[0]).is_dir():
        return found
    siblings = [near.parent / f"{parts[0]}.py", *REPO.glob(f"scripts/**/{parts[0]}.py")]
    return [f for f in siblings if f.is_file()][:1]


@pytest.mark.skipif(sys.version_info < (3, 10), reason="needs sys.stdlib_module_names")
def test_the_server_can_load_every_test():
    """The 7:15 update keeps new code only if these tests run there. On Dec 30, 2026 a research
    file imported pyarrow, which the server lacks, and that kept a loss-limit fix off the server."""
    provided = ON_THE_SERVER | sys.stdlib_module_names
    missing, seen, todo = set(), set(), sorted((REPO / "tests").glob("*.py"))
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for name in imports_at_the_top(path):
            top = name.split(".")[0]
            ours = our_files(name, path)
            todo += ours
            if not ours and top not in provided and not (REPO / top).is_dir():
                missing.add(f"{path.relative_to(REPO)} imports {top}")
    assert not missing


# ---------------------------------------------------------------- bot keys
KEY, SECRET = "PKMADEUPKEY000000000000001", "madeUpSecret0000000000000000000000000000abcd"
BLOCK = f"""# from my .env
ALPACA_BASE_URL=https://paper-api.alpaca.markets
ALPACA_API_KEY={KEY}
ALPACA_API_SECRET={SECRET}"""


def paste(text, result):
    """Paste `text` into `bot keys` on a terminal; return (key and secret, what the terminal shows)"""
    read_keys = re.search(r"^read_keys\(\) {.*?^}$", (SERVER / "bot").read_text(), re.M | re.S)[0]
    code = f'set -euo pipefail\n{read_keys}\nread_keys\necho "$key $secret" > "{result}"'
    screen, terminal = pty.openpty()
    bot = subprocess.Popen(["bash", "-c", code], stdin=terminal, stdout=terminal, stderr=terminal)
    shown = b""
    while b"while you paste." not in shown:
        shown += os.read(screen, 1024)
    os.write(screen, text.encode())
    assert bot.wait(timeout=30) == 0
    os.write(terminal, b"END")
    while b"END" not in shown:
        shown += os.read(screen, 1024)
    os.close(terminal)
    os.close(screen)
    return result.read_text().split(), shown.decode()


@pytest.mark.parametrize(
    "text",
    [
        f"{BLOCK}\n",
        f"{BLOCK} and some words\n",
        f"{BLOCK}\nALERT_URL=https://ntfy.example/topic\n",
        f"{KEY}\n{SECRET}\n",
        f"{SECRET}\n{KEY}\n",
        f"\n export ALPACA_API_KEY = '{KEY}' \nALPACA_API_SECRET=\"{SECRET}\"\n",
    ],
    ids=["block", "words after it", "more settings", "one by one", "secret first", "quotes"],
)
def test_the_keys_can_be_pasted_in_any_way_and_never_show(text, tmp_path):
    keys, shown = paste(text, tmp_path / "result")
    assert keys == [KEY, SECRET]
    assert KEY not in shown and SECRET not in shown


# ---------------------------------------------------------------- update.sh
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
ENV = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}


def git(folder, *args):
    return subprocess.run(
        [*GIT, *args], cwd=folder, env=ENV, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def server(tmp_path):
    """A server with a copy of the repo, whose 'tests' pass unless the commit has a file `broken`"""
    github, box = tmp_path / "github", tmp_path / "server"
    (github / "deploy" / "server").mkdir(parents=True)
    (github / "config").mkdir()
    shutil.copy(SERVER / "update.sh", github / "deploy" / "server")
    (github / "deploy" / "server" / "requirements.txt").write_text("numpy\n")
    (github / "config" / "selected_pairs.json").write_text("from GitHub")
    (github / "code.txt").write_text("1")
    (github / ".gitignore").write_text(".venv/\ndata/\n*.log\n")
    git(github, "init", "-q", "-b", "main")
    git(github, "add", "-A")
    git(github, "commit", "-q", "-m", "first")
    git(tmp_path, "clone", "-q", str(github), str(box))
    (box / ".venv" / "bin").mkdir(parents=True)
    for name, body in (("python", "[ ! -e broken ]"), ("pip", 'echo "$@" >> pip.log')):
        tool = box / ".venv" / "bin" / name
        tool.write_text(f"#!/bin/bash\n{body}\n")
        tool.chmod(0o755)
    (box / "config" / "selected_pairs.json").write_text("from this server's scan")

    def push(**files):
        for name, text in files.items():
            (github / name).write_text(text)
        git(github, "add", "-A")
        git(github, "commit", "-q", "-m", "change")

    def update():
        return subprocess.run(
            ["bash", "deploy/server/update.sh"], cwd=box, env=ENV, capture_output=True, text=True
        )

    return box, push, update


def test_new_code_is_used_when_its_tests_pass(server):
    box, push, update = server
    assert "Already up to date" in update().stdout
    push(**{"code.txt": "2", "config/selected_pairs.json": "newer, from GitHub"})
    result = update()
    assert result.returncode == 0, result.stderr
    assert (box / "code.txt").read_text() == "2"
    assert (box / "config" / "selected_pairs.json").read_text() == "from this server's scan"
    assert not (box / "pip.log").exists()  # the requirements did not change


def test_new_code_is_dropped_when_its_tests_fail(server):
    box, push, update = server
    push(**{"code.txt": "2", "broken": "", "deploy/server/requirements.txt": "pandas\n"})
    result = update()
    assert result.returncode == 1
    assert "failed its tests" in result.stdout
    assert (box / "code.txt").read_text() == "1"
    assert (box / "config" / "selected_pairs.json").read_text() == "from this server's scan"
    assert len((box / "pip.log").read_text().splitlines()) == 2  # there and back


# ---------------------------------------------------------------- alerts
def test_an_alert_goes_to_the_phone_when_there_is_no_mac(monkeypatch):
    sent = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def urlopen(request, timeout):
        sent.append((request.full_url, request.get_header("Title"), request.data.decode()))
        return Reply()

    def no_osascript(*_, **__):
        raise FileNotFoundError

    monkeypatch.setenv("ALERT_URL", "https://ntfy.example/topic")
    monkeypatch.setattr(notify.urllib.request, "urlopen", urlopen)
    assert notify.notify("Trading bot – Tue", "P&L −$3 " + "x" * 300, run=no_osascript)
    url, title, message = sent[0]
    assert (url, title) == ("https://ntfy.example/topic", "Trading bot ? Tue")
    assert message.startswith("P&L −$3") and len(message) == 240


def test_a_failed_alert_never_stops_the_bot(monkeypatch):
    def refuse(*_, **__):
        raise OSError("no network")

    monkeypatch.setenv("ALERT_URL", "https://ntfy.example/topic")
    monkeypatch.setattr(notify.urllib.request, "urlopen", refuse)
    assert notify.notify("title", "message", run=refuse) is False


def test_a_mistyped_alert_address_never_stops_the_bot():
    assert notify.push("not a url", "title", "message") is False
