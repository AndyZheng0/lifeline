
import os
import shutil
import subprocess
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / (
    "unsloth_Qwen3.5-2B__project-"
    "qwen3.5-customer-churn-new_1796002959"
)

HOST = "127.0.0.1"
PORT = 8888

if not MODEL_PATH.is_dir():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

unsloth = shutil.which("unsloth")

if not unsloth:
    raise RuntimeError("Unsloth CLI not found in PATH.")

env = os.environ.copy()
env["UNSLOTH_SYSTEMONE_MODEL"] = str(MODEL_PATH)
env["UNSLOTH_SYSTEMONE_DEVICE"] = "gpu"
env.pop("UNSLOTH_SYSTEMONE_DISABLE", None)

print("=== Lifeline Model Server ===")
print(f"Model: {MODEL_PATH.name}")
print(f"Base URL: http://{HOST}:{PORT}")
print(f"Decision API: http://{HOST}:{PORT}/v1/systemone")

try:
    subprocess.run(
        [
            unsloth,
            "studio",
            "-H", HOST,
            "-p", str(PORT),
        ],
        env=env,
        check=True,
    )
except KeyboardInterrupt:
    print("\nServer stopped.")
