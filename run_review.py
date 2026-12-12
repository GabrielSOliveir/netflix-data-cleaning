"""Start both local services, verify readiness and run the review from one terminal."""
import argparse
import os
from contextlib import ExitStack
import subprocess
import sys
import time
import webbrowser

import httpx

from ranking import ROOT, serving_folder
from review_live import check


def start(stack, args, health):
    process = subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT)
    stack.callback(stop, process)
    with httpx.Client(timeout=1, trust_env=False) as client:
        for _ in range(120):
            if process.poll() is not None:
                raise SystemExit(f"{args[0]} exited. Check dependencies and ports.")
            try:
                if client.get(health).is_success:
                    return process
            except httpx.RequestError:
                pass
            time.sleep(.25)
    raise SystemExit(f"Timeout waiting for {health}")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Shut down after the HTTP tests")
    args = parser.parse_args()
    api = "http://127.0.0.1:8000"
    ui = "http://127.0.0.1:8501"
    os.environ["PICKS_API_URL"] = api
    with httpx.Client(trust_env=False, timeout=1) as client:
        for url in (api, ui):
            try:
                client.get(url)
            except httpx.ConnectError:
                continue
            raise SystemExit(f"{url} is already in use. Stop the earlier service before starting.")
    with ExitStack() as stack:
        service = start(stack, ["uvicorn", "api:app", "--host", "127.0.0.1",
                                "--port", "8000", "--no-access-log"], api + "/docs")
        page = start(stack, ["streamlit", "run", "streamlit_app.py", "--server.address", "127.0.0.1",
                             "--server.port", "8501", "--server.headless", "true",
                             "--browser.gatherUsageStats", "false"], ui + "/_stcore/health")
        if (serving_folder().parent / "review_members.txt").is_file():
            check(api, strict=args.check_only)
        elif args.check_only:
            raise SystemExit("Provide review_members.txt first.")
        else:
            print("No review list supplied. Skipping the latency benchmark.")
        if args.check_only:
            return
        print(f"Open {ui} | API {api}/docs | Ctrl+C stops both services.", flush=True)
        webbrowser.open(ui)
        while service.poll() is None and page.poll() is None:
            time.sleep(.5)
        raise SystemExit("One of the local services stopped unexpectedly.")


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        pass
