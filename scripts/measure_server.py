"""Start the small public server, check photos one after another, and print the time and peak memory.

    python scripts/measure_server.py [photo ...]

Uses the real models and a temporary folder. Memory is the total for the API and the worker.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
PORT = "8011"
URL = f"http://127.0.0.1:{PORT}/api/v1/intelligence"
PHOTOS = [ROOT / "frontend/public/examples/edited-photo/source.jpg",
          ROOT / "eval/faces/test/fake/test_fake_05.jpg"]


def memory_mb(server: psutil.Process) -> float:
    total = 0
    for process in [server, *server.children(recursive=True)]:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / 2**20


def wait_until_up(client: httpx.Client) -> None:
    for _ in range(120):
        try:
            client.get(f"{URL}/limits")
            return
        except httpx.TransportError:
            time.sleep(0.5)
    raise SystemExit("The server did not start.")


def main() -> None:
    photos = [Path(arg) for arg in sys.argv[1:]] or PHOTOS
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        env = {**os.environ, "PORT": PORT, "HOST": "127.0.0.1", "DEEPSHIELD_IMAGE_ONLY": "1",
               "DEEPSHIELD_MAX_UPLOAD_MB": "10", "DEEPSHIELD_DATABASE_PATH": str(Path(folder) / "jobs.sqlite3")}
        started = time.perf_counter()
        process = subprocess.Popen([sys.executable, str(ROOT / "scripts/cloud_entrypoint.py")], cwd=ROOT, env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        server, peak, stop = psutil.Process(process.pid), [0.0], threading.Event()

        def watch() -> None:
            while not stop.wait(0.1):
                peak[0] = max(peak[0], memory_mb(server))

        try:
            with httpx.Client(timeout=30) as client:
                wait_until_up(client)
                print(f"Server up after {time.perf_counter() - started:.1f} s, using {memory_mb(server):.0f} MB")
                threading.Thread(target=watch, daemon=True).start()
                for photo in photos:
                    begin = time.perf_counter()
                    reply = client.post(f"{URL}/jobs", files={"file": (photo.name, photo.read_bytes())})
                    reply.raise_for_status()
                    job = reply.json()
                    while job["status"] in ("queued", "running") and time.perf_counter() - begin < 120:
                        time.sleep(0.2)
                        job = client.get(f"{URL}/jobs/{job['job_id']}").json()
                    print(f"{photo.parent.name}/{photo.name}: {job['status']} in {time.perf_counter() - begin:.1f} s")
                print(f"Peak memory while checking: {peak[0]:.0f} MB")
                client.get(f"{URL}/models", timeout=120)
                print(f"Peak memory if someone also opens /models: {max(peak[0], memory_mb(server)):.0f} MB")
        finally:
            stop.set()
            for child in server.children(recursive=True):
                child.kill()
            process.kill()
            process.wait()


if __name__ == "__main__":
    main()
