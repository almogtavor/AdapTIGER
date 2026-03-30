"""
Autopilot: keeps TIGER training jobs alive across SLURM's 24H wall-time limit.

Polls `squeue` every few minutes. If a tracked job is no longer queued (finished
or killed), resubmits it. Handles both the original lr=0.001 continuation run
and the lr=0.0005 run.

Usage:
    nohup python runs_autopilot.py &> logs/autopilot.log &
"""

import subprocess
import time
import os
import sys
from datetime import datetime

POLL_INTERVAL = 300  # seconds between checks
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Each run: name, env vars to pass to sbatch, and the current job ID (filled at startup)
RUNS = [
    {
        "name": "lr1e3-resume",
        "env": {
            "TIGER_ORIGINAL_JOB_ID": "157735",
            "CONFIG_FILE": "configs/tiger-echoset-8gpu.yml",
        },
        "job_id": None,
    },
    {
        "name": "lr5e4",
        "env": {
            "CONFIG_FILE": "configs/tiger-echoset-8gpu-lr5e4.yml",
        },
        "job_id": None,
    },
]


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def get_user_tiger_jobs():
    """Return set of SLURM job IDs for tiger-train jobs belonging to $USER."""
    try:
        result = subprocess.run(
            ["squeue", "-u", os.environ["USER"], "-n", "tiger-train",
             "--noheader", "-o", "%i %T"],
            capture_output=True, text=True, timeout=30,
        )
        jobs = {}
        for line in result.stdout.strip().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                jobs[parts[0]] = parts[1]  # job_id -> state
        return jobs
    except Exception as e:
        log(f"WARNING: squeue failed: {e}")
        return {}


def job_finished_successfully(run):
    """Check if training already completed (all epochs done)."""
    env = run["env"]
    config_file = os.path.join(PROJECT_DIR, env.get("CONFIG_FILE", ""))
    if not os.path.isfile(config_file):
        return False
    try:
        import yaml
        with open(config_file) as f:
            config = yaml.safe_load(f)
        max_epochs = config.get("training", {}).get("epochs", 100)
        exp_name = config.get("exp", {}).get("exp_name", "")
        orig_id = env.get("TIGER_ORIGINAL_JOB_ID", "")
        if orig_id:
            exp_name = f"{exp_name}-{orig_id}"
        exp_dir = os.path.join(PROJECT_DIR, "Experiments", "checkpoint", exp_name)
        best_model = os.path.join(exp_dir, "best_model.pth")
        if not os.path.isfile(best_model):
            return False
        # Check the log for completion
        last_ckpt = os.path.join(exp_dir, "last.ckpt")
        if os.path.isfile(last_ckpt):
            # If the checkpoint exists, check if it reached max_epochs
            # by looking for "Finished Training" in the most recent log
            if run["job_id"]:
                log_file = os.path.join(PROJECT_DIR, "logs", f"train.{run['job_id']}.log")
                if os.path.isfile(log_file):
                    tail = subprocess.run(
                        ["tail", "-100", log_file],
                        capture_output=True, text=True, timeout=10,
                    )
                    if "Finished Training" in tail.stdout:
                        return True
    except Exception as e:
        log(f"WARNING: could not check completion for {run['name']}: {e}")
    return False


def submit_run(run):
    """Submit a training job and return the new job ID."""
    env = os.environ.copy()
    env.update(run["env"])
    try:
        result = subprocess.run(
            ["sbatch", "train.slurm"],
            capture_output=True, text=True, timeout=30,
            cwd=PROJECT_DIR, env=env,
        )
        if result.returncode == 0:
            # "Submitted batch job 12345"
            job_id = result.stdout.strip().split()[-1]
            return job_id
        else:
            log(f"ERROR: sbatch failed for {run['name']}: {result.stderr.strip()}")
            return None
    except Exception as e:
        log(f"ERROR: sbatch exception for {run['name']}: {e}")
        return None


def main():
    log("Autopilot starting")
    log(f"Project dir: {PROJECT_DIR}")
    log(f"Poll interval: {POLL_INTERVAL}s")

    # Seed initial job IDs from currently running tiger-train jobs
    active = get_user_tiger_jobs()
    if active:
        log(f"Found existing tiger-train jobs: {active}")
    else:
        log("No existing tiger-train jobs found, will submit all runs")

    # Try to match existing jobs to runs by checking their env/logs
    # If we can't match, just submit fresh
    for run in RUNS:
        if run["job_id"] is None and not job_finished_successfully(run):
            job_id = submit_run(run)
            if job_id:
                run["job_id"] = job_id
                log(f"Submitted {run['name']} as job {job_id}")
            else:
                log(f"Failed to submit {run['name']}")
        elif job_finished_successfully(run):
            log(f"{run['name']} already finished, skipping")

    # Main loop
    while True:
        time.sleep(POLL_INTERVAL)

        all_done = True
        active = get_user_tiger_jobs()

        for run in RUNS:
            if job_finished_successfully(run):
                log(f"{run['name']} completed training")
                continue

            all_done = False
            job_id = run["job_id"]

            if job_id and job_id in active:
                state = active[job_id]
                log(f"{run['name']} job {job_id} is {state}")
                continue

            # Job is gone - resubmit
            if job_id:
                log(f"{run['name']} job {job_id} no longer in queue, resubmitting...")
            new_id = submit_run(run)
            if new_id:
                run["job_id"] = new_id
                log(f"{run['name']} resubmitted as job {new_id}")
            else:
                log(f"{run['name']} resubmit failed, will retry next cycle")

        if all_done:
            log("All runs finished. Autopilot exiting.")
            break

    log("Autopilot stopped")


if __name__ == "__main__":
    main()
