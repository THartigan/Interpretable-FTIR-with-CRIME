import sys
import os
import time
import subprocess
import argparse
import signal
import threading

parser = argparse.ArgumentParser()
parser.add_argument("--sweep_key", type=str, required=True, help="W&B Sweep Key")
parser.add_argument("--max_concurrent", type=int, default=2)
args = parser.parse_args()

# Use the same interpreter that's running this script -> avoids PATH issues on macOS
cmd = [sys.executable, "-m", "wandb", "agent",
       f"tjh200-university-of-cambridge/TROPHY/{args.sweep_key}"]

# Environment: ensure PATH is reasonable and (optionally) provide the API key
env = os.environ.copy()
# Ensure Python children (agent -> train.py) flush output when writing to a pipe
env["PYTHONUNBUFFERED"] = "1"
# If you haven't already run `wandb login` for this user/session, uncomment:
# env["WANDB_API_KEY"] = "<your_api_key_here>"
# If you insist on invoking 'wandb' directly, macOS/Homebrew often lives here:
# env["PATH"] = env.get("PATH","") + os.pathsep + "/opt/homebrew/bin:/usr/local/bin"

processes = []
shutdown = threading.Event()

def terminate_all(reason="shutdown"):
    """Send escalating signals to each agent's process group."""
    if shutdown.is_set():
        return
    shutdown.set()
    print(f"\nStopping agents due to {reason}...", flush=True)

    # Send SIGINT first for graceful shutdown
    for p in processes:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGINT)  # needs start_new_session=True
            except Exception:
                p.terminate()

    # Give them a moment to exit cleanly
    time.sleep(5)

    # Escalate to SIGTERM
    for p in processes:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                p.terminate()

    time.sleep(5)

    # Final escalation to SIGKILL
    for p in processes:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                p.kill()

def handle_sigint(signum, frame):
    terminate_all("Ctrl+C")

signal.signal(signal.SIGINT, handle_sigint)

print(f"Starting {args.max_concurrent} concurrent W&B agents", flush=True)
try:
    for i in range(args.max_concurrent):
        p = subprocess.Popen(
            cmd,
            env=env,
            start_new_session=True,             # makes p.pid == its process group id
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,                          # line-buffered read on our side
        )
        processes.append(p)
        print(f"Launched agent {i} (pid={p.pid})", flush=True)
        time.sleep(15)  # stagger starts to ease API variance

    # --- Stream output from all agents concurrently ---
    def stream_output(proc: subprocess.Popen):
        if not proc.stdout:
            return
        for line in proc.stdout:
            # line already includes '\n'; keep it and prefix with pid
            print(f"[agent {proc.pid}] {line}", end="", flush=True)

    threads = []
    for p in processes:
        t = threading.Thread(target=stream_output, args=(p,), daemon=True)
        t.start()
        threads.append(t)

    # Wait for agents to finish (or until Ctrl+C triggers termination)
    exit_codes = {}
    for p in processes:
        ret = p.wait()
        exit_codes[p.pid] = ret
        print(f"Agent {p.pid} exited with code {ret}", flush=True)

    # Drain any remaining output
    for t in threads:
        t.join(timeout=0.5)

except KeyboardInterrupt:
    # Redundant with the signal handler, but safe
    terminate_all("KeyboardInterrupt")
finally:
    # Ensure everything is dead even if an exception occurs
    terminate_all("finalize")