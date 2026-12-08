"""One-command Stage05/06: grid -> immutable CV lock -> retrain -> test."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id",default="final_20261208")
    args=parser.parse_args()
    env=os.environ.copy()
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        env[name]="1"
    for phase in ("run_cv","run_final"):
        command=[sys.executable,"-m",f"assignments.bt3.stage05_06.{phase}","--project-root",str(args.project_root),"--run-id",args.run_id]
        result=subprocess.run(command,env=env,check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__=="__main__":sys.exit(main())
