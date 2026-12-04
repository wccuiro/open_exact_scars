import subprocess
import sys

cmd = (
    "export PATH=/home/wccuirom/.cargo/bin:/usr/local/bin:/usr/bin:/bin && "
    "cd /mnt/c/Users/wey09/Documents/repos/open_exact_scars/rust && "
    "SCARS_DATA_DIR=/mnt/c/Users/wey09/Documents/repos/open_exact_scars/latex/presentation/data "
    "cargo run --release --example floquet_on_off_traj -- 20 128"
)
res = subprocess.run(["wsl", "-e", "bash", "-c", cmd], text=True)
sys.exit(res.returncode)
