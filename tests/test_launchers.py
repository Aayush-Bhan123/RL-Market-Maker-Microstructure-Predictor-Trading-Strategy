"""The scheduled jobs call scripts that exist, with options those scripts accept."""

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
OPTION = r"--[a-z][a-z-]*"


def commands(launcher: Path) -> list:
    """(script, options) of every python command, with the $..._FLAG variables filled in"""
    text = re.sub(r"\\\n\s*", " ", launcher.read_text())
    flags = {}
    for name, value in re.findall(r'(\w+_FLAG)="([^"]*)"', text):
        flags[name] = f"{flags.get(name, '')} {value}"
    found = []
    for script, rest in re.findall(r"python3 (scripts/\S+\.py)(.*)", text):
        rest = re.sub(r"\$(\w+_FLAG)", lambda m: flags[m[1]], rest)
        found.append((script, set(re.findall(OPTION, rest))))
    return found


@pytest.mark.parametrize("launcher", ["scripts/daily_autorun.sh", "scripts/weekend_scan.sh"])
def test_every_command_exists_and_accepts_its_options(launcher):
    found = commands(REPO / launcher)
    assert found
    for script, options in found:
        accepted = set(re.findall(rf'"({OPTION})"', (REPO / script).read_text()))
        assert options <= accepted, f"{script} does not accept {options - accepted}"


@pytest.mark.parametrize("launcher", ["scripts/daily_autorun.sh", "scripts/weekend_scan.sh"])
def test_the_launcher_runs_in_the_repo_it_belongs_to(launcher):
    path = REPO / launcher
    line = next(ln for ln in path.read_text().splitlines() if ln.startswith("PROJ_DIR="))
    command = ["bash", "-c", f'{line}; echo "$PROJ_DIR"', str(path)]
    found = subprocess.run(command, capture_output=True, text=True, cwd="/")
    assert Path(found.stdout.strip()).resolve() == REPO


def test_the_strategies_that_lose_money_are_off():
    text = (REPO / "scripts/daily_autorun.sh").read_text()
    on = dict(re.findall(r'^(\w+)="\$\{\1:-([01])\}"', text, re.M))
    off = {"PAIRS", "SECTOR_ROTATION", "GAP_FADE", "INTRADAY_SCALP", "ORDER_FLOW", "FACTOR_TRADE"}
    assert {name for name in off if on[name] != "0"} == set()
    assert on["VOL_MEANREV"] == "1"
    # the off switch reaches the session, and the launch line prints what is on
    line = next(ln for ln in text.splitlines() if ln.startswith('echo "On (1) or off (0)'))
    values = "PAIRS=0 SECTOR_ROTATION=0 VOL_MEANREV=1 GAP_FADE=0 RUN_LOG=/dev/stdout"
    said = subprocess.run(["bash", "-c", f"{values}; {line}"], capture_output=True, text=True)
    assert "pairs 0, sector rotation 0, VXX short 1, gap fade 0" in said.stdout
    assert ("scripts/live/monday_session.py", "--no-pairs") in {
        (script, option)
        for script, options in commands(REPO / "scripts/daily_autorun.sh")
        for option in options
    }


def test_the_daily_job_runs_the_whole_day():
    scripts = [Path(script).stem for script, _ in commands(REPO / "scripts/daily_autorun.sh")]
    assert scripts[0] == "premarket_check"
    assert scripts[-3:] == ["monday_session", "generate_daily_report", "daily_review"]


@pytest.mark.parametrize("job", sorted((REPO / "deploy").glob("*.plist")), ids=lambda p: p.stem)
def test_every_launchd_job_points_at_a_file_in_the_repo(job):
    paths = re.findall(r"<string>/Users/[^/]+/[^/]+/(scripts/[^<]+)</string>", job.read_text())
    assert paths and all((REPO / path).is_file() for path in paths)
