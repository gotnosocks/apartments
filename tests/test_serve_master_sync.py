import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops/serve-master-sync"
SYSTEMD_DIR = ROOT / "ops/systemd"

SYNCED_SERVICES = {
    "apartments-city-fetch.service",
    "apartments-deals-daily.service",
    "apartments-nj-fetch.service",
    "apartments-streeteasy-topup.service",
    "apartments-streeteasy-backup.service",
    "apartments-modal-cleanup.service",
    "apartments-registry-extend.service",
}


def _git(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _setup_remote_and_clone(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    serve = tmp_path / "serve-master"

    _git("init", "--bare", "--initial-branch=master", str(remote))
    _git("clone", str(remote), str(seed))
    _git("config", "user.name", "Test User", cwd=seed)
    _git("config", "user.email", "test@example.com", cwd=seed)

    (seed / "version.txt").write_text("v1\n")
    _git("add", "version.txt", cwd=seed)
    _git("commit", "-m", "initial", cwd=seed)
    _git("push", "origin", "master", cwd=seed)
    first_sha = _git("rev-parse", "HEAD", cwd=seed)

    _git("clone", str(remote), str(serve))
    _git("checkout", "--quiet", "--detach", first_sha, cwd=serve)
    return remote, seed, serve, first_sha


def _push_new_commit(seed: Path, version: str, extra_files: int = 1) -> str:
    (seed / "version.txt").write_text(f"{version}\n")
    for idx in range(extra_files):
        (seed / f"file_{idx}.txt").write_text(f"{version}-{idx}\n")
    _git("add", ".", cwd=seed)
    _git("commit", "-m", f"update to {version}", cwd=seed)
    _git("push", "origin", "master", cwd=seed)
    return _git("rev-parse", "HEAD", cwd=seed)


def test_serve_master_sync_is_executable():
    assert SCRIPT.is_file()
    assert os.access(SCRIPT, os.X_OK)


def test_serve_master_sync_updates_detached_clone(tmp_path: Path):
    _, seed, serve, first_sha = _setup_remote_and_clone(tmp_path)
    (serve / "version.txt").write_text("stray local change\n")

    second_sha = _push_new_commit(seed, "v2")
    assert second_sha != first_sha

    lock_path = tmp_path / "nested/locks/serve-master.lock"
    env = {**os.environ, "SERVE_MASTER_LOCK": str(lock_path)}

    result = subprocess.run(
        [str(SCRIPT), str(serve), "origin", "master"],
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert _git("rev-parse", "HEAD", cwd=serve) == second_sha
    assert (serve / "version.txt").read_text() == "v2\n"
    assert lock_path.exists()


def test_serve_master_sync_concurrent_callers_have_no_index_lock_race(tmp_path: Path):
    _, seed, serve, _ = _setup_remote_and_clone(tmp_path)
    second_sha = _push_new_commit(seed, "v2", extra_files=40)

    lock_path = tmp_path / "tmp/serve-master.lock"
    env = {**os.environ, "SERVE_MASTER_LOCK": str(lock_path)}

    procs = [
        subprocess.Popen(
            [str(SCRIPT), str(serve), "origin", "master"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(6)
    ]

    results = [(proc.communicate(), proc.returncode) for proc in procs]
    for (stdout, stderr), returncode in results:
        combined = stdout + stderr
        assert returncode == 0, f"sync failed (rc={returncode}): {combined}"
        assert "index.lock" not in combined

    assert _git("rev-parse", "HEAD", cwd=serve) == second_sha
    assert not (serve / ".git/index.lock").exists()


def test_systemd_services_use_locked_serve_master_sync():
    service_files = sorted(SYSTEMD_DIR.glob("*.service"))
    assert service_files

    synced_found: set[str] = set()
    for path in service_files:
        lines = [
            line.strip()
            for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        for line in lines:
            assert "git -C /data1/apartments/serve/master" not in line, (
                f"{path.name} runs unlocked git against /data1/apartments/serve/master: {line}"
            )
        if (
            "ExecStartPre=-/data1/apartments/serve/master/ops/serve-master-sync"
            in lines
        ):
            synced_found.add(path.name)

    assert synced_found == SYNCED_SERVICES
