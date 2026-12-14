import subprocess
from pathlib import Path

from dotenv import set_key


# Helpers
def run_cmd(cmd: str, shell: bool = False) -> None:
    subprocess.run(cmd.split(" ") if not shell else cmd, check=False, shell=shell)


# Setup dotenv
env = {
    "MPDD_DEVICE": "cpu",
    "MPDD_MODEL_CKPT": "./model/patchcore_resnet18/model.ckpt",
    "MPDD_DATA_DIR": "./data",
    "PYTORCH_ENABLE_MPS_FALLBACK": "1",
}

env_path = Path(".env")
env_path.touch(exist_ok=True)

for k, v in env.items():
    set_key(dotenv_path=env_path, key_to_set=k, value_to_set=v)

# Pull in artifacts
ARTIFACTS_PATH = Path("~/Downloads/20261214-kgk-mpdd-artifacts.zip").expanduser()
unzip_path = ARTIFACTS_PATH.parent

# Unzip and copy to appropriate locations from Downloads folder
unzip_cmd = f"unzip {ARTIFACTS_PATH} -d {unzip_path.resolve()}"
print(f"Unzipping to {unzip_path}")
run_cmd(unzip_cmd, shell=True)

cp_cmd = f"mv '{unzip_path}/{ARTIFACTS_PATH.stem}'/* ."
run_cmd(cp_cmd, shell=True)

# Link dataset
print(
    """Download the Metal Parts Defect Detection dataset:
 https://drive.google.com/file/d/1b3dcRqTXR7LZkOEkVQ9qO_EcKzzC2EEI/view?usp=drive_link"""
)
dataset_file = Path(
    input("Enter path to dataset (defaults to ~/Downloads/anomaly_dataset): ")
    or "~/Downloads/anomaly_dataset"
).expanduser()

ln_cmd = f"ln -s {dataset_file} ./data"
run_cmd(ln_cmd)
