import subprocess
import time
import sys
import argparse
import itertools

# ── Shared infrastructure ──────────────────────────────────────────────────────
IMAGE = 'registry.rcp.epfl.ch/upmwmathis-mirzaei/robust-cebra:v0.9'
GPU, CPU = 1, 4
MEMORY = '64Gi'
NODE_POOLS = 'h200'
PROJECT = 'upmwmathis-mirzaei'
PVC_HOME = 'home:/home/mirzaei'
PVC_SCRATCH = 'upmwmathis-scratch:/data'

VENV_PYTHON = "/data/hossein/aj_project/.venv/bin/python"


def cmd_prefix(workdir):
    return (
        f"cd {workdir} && "
        f"{VENV_PYTHON} -m torch.distributed.run "
        "--nnodes=1 --nproc_per_node=1 --log-dir logs"
    )


def run_command(cmd):
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if result.returncode != 0:
        print(f"Error (code {result.returncode}): {result.stderr}", file=sys.stderr)
    else:
        print(result.stdout)
    return result.returncode


def build_combinations(exp):
    if "combinations" in exp:
        combos = [dict(c) for c in exp["combinations"]]
    else:
        keys = list(exp["grid"].keys())
        values = list(exp["grid"].values())
        combos = [dict(zip(keys, v)) for v in itertools.product(*values)]
    if "filter" in exp:
        combos = [c for c in combos if exp["filter"](c)]
    return combos


def default_job_id(prefix, idx, _combo):
    return f"{prefix}-{idx}"


def submit_job(job_id, workdir, cli_args, py_file):
    inner_cmd = (
        f"{cmd_prefix(workdir)} --rdzv-id {job_id} --redirects 3 --tee 3 "
        f"{py_file} {cli_args} --outputDir run_{job_id}"
    )
    bash_command = f"bash -lc '{inner_cmd}'"
    return (
        f"runai submit --name {job_id} "
        f"--image {IMAGE} "
        f"--gpu {GPU} --cpu {CPU} --memory {MEMORY} "
        f"--node-pools {NODE_POOLS} --large-shm "
        f"--pvc {PVC_HOME} --pvc {PVC_SCRATCH} "
        f"-e HOME=/home/mirzaei -e PYTHONUNBUFFERED=1 "
        f"-p {PROJECT} --run-as-user "
        f"--command -- /usr/local/bin/uid_fix_entrypoint.sh {bash_command}"
    )


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--remove', action='store_true', help='Delete all existing jobs.')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without executing.')
    return parser


def run_experiment(exp, args, py_file):
    combos = build_combinations(exp)
    prefix = exp["name"]
    build_job_id = exp.get("build_job_id", default_job_id)
    print(f"[{prefix}] Total valid combinations: {len(combos)}")

    for idx, combo in enumerate(combos, start=1):
        job_id = build_job_id(prefix, idx, combo)

        if args.remove:
            run_command(f"runai delete job {job_id}")
            time.sleep(1)
        else:
            cli_args = exp["build_args"](combo)
            job_py = exp["get_py_file"](combo) if "get_py_file" in exp else py_file
            submit_cmd = submit_job(job_id, exp["workdir"], cli_args, job_py)

            if args.dry_run:
                print(f"[dry-run] {submit_cmd}")
            else:
                run_command(submit_cmd)

        print(f"  {job_id} | " + ", ".join(
            f"{k}: {v}" for k, v in combo.items() if k != "id"
        ))

    if args.remove:
        print(f"[{prefix}] All jobs removed.")
