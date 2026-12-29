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


def test_the_daily_job_runs_the_whole_day():
    scripts = [Path(script).stem for script, _ in commands(REPO / "scripts/daily_autorun.sh")]
    assert scripts[0] == "premarket_check"
    assert scripts[-3:] == ["monday_session", "generate_daily_report", "daily_review"]


@pytest.mark.parametrize("job", sorted((REPO / "deploy").glob("*.plist")), ids=lambda p: p.stem)
def test_every_launchd_job_points_at_a_file_in_the_repo(job):
    paths = re.findall(r"<string>/Users/[^/]+/[^/]+/(scripts/[^<]+)</string>", job.read_text())
    assert paths and all((REPO / path).is_file() for path in paths)
