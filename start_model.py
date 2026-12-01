
import argparse
import os
import shutil
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from model_download import ensure_model

load_dotenv(Path(__file__).resolve().parent / '.env')

HOST = "127.0.0.1"
parser = argparse.ArgumentParser(description='Start the local LifeLine Decision model.')
parser.add_argument('--port', type=int, default=8888, help='Local Decision API port (default: 8888).')
PORT = parser.parse_args().port
if not 1 <= PORT <= 65535:
    parser.error('Choose a port between 1 and 65535.')


unsloth = shutil.which("unsloth")

if not unsloth:
    raise RuntimeError("Unsloth CLI not found in PATH.")

MODEL_PATH = ensure_model()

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
