"""Launch a repaired fixed-roster experiment, or run CPU-only input checks."""

import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

BASE = Path("/public/trb/scholarevolve-appworld-qwen36-3190449")
REPAIR = BASE / "repairs/appworld-dependencies-v1"


def original_gpu_guard():
    inputs = BASE / "inputs"
    sys.path.insert(0, str(inputs))
    spec = spec_from_file_location("original_guard", inputs / "launch-gpu0-3.py")
    guard = module_from_spec(spec)
    spec.loader.exec_module(guard)
    return guard


def check_controls():
    receipt = json.loads((REPAIR / "verification/repaired-controls.json").read_bytes())
    if (receipt.get("environment") != "repaired" or receipt.get("all_controls_passed") is not True
            or receipt.get("matches_expected_behavior") is not True or receipt.get("data_version") != "0.2.0"
            or receipt.get("versions", {}).get("sqlmodel") != "0.0.44"
            or receipt.get("versions", {}).get("sqlalchemy") != "2.0.52"
            or receipt.get("script_sha256") != sha256((REPAIR/"verify_appworld_repair.py").read_bytes()).hexdigest()):
        raise RuntimeError("The repaired Amazon, Venmo and native grading controls must pass before launch")


def foreign_processes(container, uuids):
    gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                   "--format=csv,noheader,nounits"], text=True, timeout=8)
    visible = {line.split(",")[1].strip() for line in gpu.splitlines()
               if "," in line and line.split(",")[0].strip() in uuids}
    owned = subprocess.check_output(["docker","top",container,"-eo","pid"],text=True,timeout=8)
    return visible.difference(line.strip() for line in owned.splitlines()[1:])


def watch(container, uuids):
    while True:
        state = subprocess.run(["docker","inspect","-f",'{{.State.Running}} {{index .Config.Labels "trb.appworld.repair"}}',container],
                               capture_output=True,text=True)
        if state.returncode or state.stdout.strip() != "true dependencies-v1":
            return
        try:
            seen = foreign_processes(container, uuids)
            if seen:
                time.sleep(2)
                if seen & foreign_processes(container, uuids):
                    subprocess.run(["docker","stop","-t","10",container],check=True)
                    print("Stopped this run after a foreign GPU process appeared",flush=True)
                    return
        except (OSError, subprocess.SubprocessError) as error:
            print(f"GPU monitoring read failed: {error}",flush=True)
        time.sleep(8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("full180","affected37"), default="full180")
    parser.add_argument("--check", action="store_true", help="CPU-only validation; no GPU or model service")
    parser.add_argument("--watch", nargs=3, metavar=("CONTAINER","GPU0","GPU3"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.watch:
        if not re.fullmatch("[a-f0-9]{64}",args.watch[0]):
            raise ValueError("Expected a full Docker container ID")
        watch(args.watch[0],set(args.watch[1:]))
        return
    os.umask(0o077)
    run = REPAIR / "runs" / args.cohort
    run.mkdir(parents=True, exist_ok=True)
    if run.resolve() != run:
        raise ValueError("Output is not an isolated repair directory")
    image = (BASE / "logs/docker-image-id.txt").read_text().strip()
    if not re.fullmatch("sha256:[0-9a-f]{64}",image):
        raise ValueError("Original container image identity is unavailable")
    command = ["docker","run","--pull","never","--init","--rm","--network","none",
               "--read-only","--cap-drop","ALL","--security-opt","no-new-privileges",
               "--user",f"{os.getuid()}:{os.getgid()}","--tmpfs","/tmp:rw,exec,size=6g",
               "-v",f"{BASE}:{BASE}:ro","-v",f"{run}:{run}:rw","--workdir",str(BASE/"src")]
    inner = ["--entrypoint","/bin/bash",image,str(REPAIR/"run_repaired_inside.sh"),args.cohort]
    check_controls()
    if args.check:
        subprocess.run(command+["--cpus","1","--memory","4g","-e","NVIDIA_VISIBLE_DEVICES=void"]+
                       inner+["--check"],check=True)
        plan_file = run / "plan.json"
        plan = json.loads(plan_file.read_bytes())
        files = ["launch_repaired.py", "run_repaired_inside.sh", "rerun_appworld.py"]
        receipt = {
            "check": "offline Docker input and CLI validation",
            "model_calls": 0, "gpu_requested": False, "docker_image": image,
            "plan_sha256": sha256(plan_file.read_bytes()).hexdigest(),
            "cohort": args.cohort,
            "batches": {b["name"]:len(b["task_ids"]) for b in plan["batches"]},
            "script_sha256": {file:sha256((REPAIR/file).read_bytes()).hexdigest() for file in files},
        }
        temporary = run / (".cpu-preflight-" + uuid4().hex + ".json")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(run / "cpu-preflight.json")
        return
    if (run/"results.json").is_file():
        print(f"Already collected: {run/'results.json'}")
        return
    guard = original_gpu_guard()
    gpu_dir = guard.private_dir(BASE.parent / "gpu-workbench/locks")
    ids = [c["uuid"] for c in guard.select_pair()]
    with ExitStack() as stack:
        for uid in sorted(ids):
            fd=os.open(gpu_dir/uid,os.O_CREAT|os.O_NOFOLLOW|os.O_RDWR,0o600)
            stack.callback(os.close,fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if ids != [c["uuid"] for c in guard.select_pair()]:
            raise RuntimeError("GPU 0 or 3 became unavailable")
        joined=",".join(ids)
        name="trb-appworld-repaired-"+args.cohort
        cid=subprocess.check_output(command+["-d","--name",name,"--label","trb.appworld.repair=dependencies-v1",
            "--cpus","12","--memory","72g",
            "--shm-size","16g","--gpus",'"device='+joined+'"',"-e","CUDA_VISIBLE_DEVICES="+joined,
            "-e","NVIDIA_VISIBLE_DEVICES="+joined]+inner,text=True).strip()
        try:
            with (run/"gpu-monitor.log").open("a") as log:
                subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"--watch",cid,*ids],
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        except BaseException:
            subprocess.run(["docker","stop","-t","10",cid],check=True)
            raise
    print(f"Started {name} on GPU 0 and 3. Logs and results: {run}")


if __name__ == "__main__":
    main()
