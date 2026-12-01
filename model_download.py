"""Fetch the trained Decision checkpoint only when local files are incomplete."""
import json
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
MODEL_REPO = 'amaust/Qwen3.5-2b-customer-churn-decision'
# Preserve the existing path used by working installations.
MODEL_DIR = ROOT / 'models' / 'unsloth_Qwen3.5-2B__project-qwen3.5-customer-churn-new_1796002959'
MANIFEST_PATH = ROOT / 'models' / 'manifest.json'


def missing_model_files():
    manifest = json.loads(MANIFEST_PATH.read_text())
    return [item['path'] for item in manifest['files']
            if not (MODEL_DIR/item['path']).is_file()
            or (MODEL_DIR/item['path']).stat().st_size != item['bytes']]


def ensure_model():
    """Reuse a complete local export offline, or download/resume from the Hub."""
    if not missing_model_files():
        return MODEL_DIR
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise RuntimeError('Install the download dependency with python -m pip install -r requirements.txt.') from None
    print(f'Downloading trained model from {MODEL_REPO} into {MODEL_DIR} (about 4.3 GiB).', flush=True)
    config = {**dotenv_values(ROOT/'.env'), **os.environ}
    try:
        snapshot_download(repo_id=MODEL_REPO, local_dir=str(MODEL_DIR),
                          token=config.get('HF_TOKEN') or None)
    except Exception as exc:
        raise RuntimeError(
            f'Model download failed ({type(exc).__name__}). Check internet access and '
            f'https://huggingface.co/{MODEL_REPO}. If access requires authentication, '
            'set HF_TOKEN in .env or log in with the Hugging Face CLI. '
            'Run startup again to resume the download.'
        ) from None
    missing = missing_model_files()
    if missing:
        raise RuntimeError('Downloaded model does not match models/manifest.json. '
                           'Missing or incomplete files: '+', '.join(missing)+
                           '. Verify the Hugging Face repository contains the complete original export.')
    return MODEL_DIR


if __name__ == '__main__':
    try:
        print(f'Model ready: {ensure_model()}')
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
