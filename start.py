"""Start the existing model launcher and dashboard without changing either."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
MODEL_NAME = 'unsloth_Qwen3.5-2B__project-qwen3.5-customer-churn-new_1796002959'
MODEL_DIR = ROOT / 'models' / MODEL_NAME


def port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except (ConnectionRefusedError, TimeoutError, socket.timeout):
        return False


def preflight(dashboard_only=False):
    missing = [name for name in ['streamlit', 'pandas', 'numpy', 'plotly', 'dotenv', 'typesafe_sdk']
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('Missing dependencies: '+', '.join(missing)+
                           '. Run python -m pip install -r requirements.txt in your .venv.')
    from dotenv import dotenv_values
    env = {**os.environ}
    # Make the standard Studio CLI location visible to the unchanged launcher.
    env['PATH'] = os.pathsep.join([str(Path(sys.executable).parent),
                                 str(Path.home()/'.local/bin'), env.get('PATH', '')])
    config = {**dotenv_values(ROOT/'.env'), **env}
    for name in ['lifeline_train.csv', 'lifeline_validation.csv', 'lifeline_test.csv']:
        if not (ROOT/'data'/name).is_file():
            raise RuntimeError(f'Missing data/{name}. Restore the repository datasets.')
    if dashboard_only:
        return env
    key = config.get('UNSLOTH_API_KEY') or config.get('unsloth_key')
    if not key or not key.strip():
        raise RuntimeError('Copy .env.example to .env and set your own Unsloth API key.')
    address = urlparse(config.get('UNSLOTH_BASE_URL') or 'http://127.0.0.1:8888')
    if address.scheme != 'http' or address.hostname not in ('localhost', '127.0.0.1') or address.port != 8888:
        raise RuntimeError('The existing model launcher serves http://127.0.0.1:8888. '
                           'Use that UNSLOTH_BASE_URL or use --dashboard-only for another server.')
    if not shutil.which('unsloth', path=env['PATH']):
        raise RuntimeError('Unsloth Studio CLI not found. Install Studio separately; see README.md.')
    if not MODEL_DIR.is_dir():
        raise RuntimeError(f'Missing model folder: {MODEL_DIR}. See models/README.md for the group transfer.')
    manifest = json.loads((ROOT/'models/manifest.json').read_text())
    for item in manifest['files']:
        path = MODEL_DIR/item['path']
        if not path.is_file() or path.stat().st_size != item['bytes']:
            raise RuntimeError(f'Missing/incomplete model file: {item["path"]}. Copy the complete model folder.')
    return env


def launch(args, env):
    options = {'start_new_session': True} if os.name != 'nt' else {
        'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP}
    return subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env, **options)


def stop(process):
    """Stop only a process tree created by this launcher, never a reused server."""
    if process is None:
        return
    if os.name == 'nt':
        if process.poll() is None:
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return
    # start_model.py owns an Unsloth child in this process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def wait_for_port(process, host, port, timeout):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Process exited before port {port} opened. Check its output above.')
        if port_open(host, port):
            return
        time.sleep(1)
    raise RuntimeError(f'Timed out waiting for port {port}. Check output or increase --startup-timeout.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dashboard-only', action='store_true',
                        help='Run the dashboard with saved predictions or an independently managed API.')
    parser.add_argument('--check', action='store_true', help='Check local setup without starting any processes.')
    parser.add_argument('--port', type=int, default=8501, help='Streamlit port (default: 8501).')
    parser.add_argument('--startup-timeout', type=int, default=600, help='Server startup limit in seconds.')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or args.port == 8888 or args.startup_timeout <= 0:
        parser.error('Choose a valid dashboard port other than 8888 and a positive startup timeout.')
    model = dashboard = None
    try:
        env = preflight(args.dashboard_only)
        if args.check:
            print('Local setup checks passed. No servers started; no API request made.')
            return 0
        # Do not start a second dashboard or model if the dashboard port is occupied.
        if port_open('127.0.0.1', args.port):
            raise RuntimeError(f'Port {args.port} is already in use. Use the existing dashboard or choose --port.')
        if not args.dashboard_only:
            if port_open('127.0.0.1', 8888):
                print('Reusing the server on port 8888; it will remain running on exit.', flush=True)
            else:
                print('Starting the existing trained model. Server output follows.', flush=True)
                model = launch(['-u', str(ROOT/'start_model.py')], env)
                wait_for_port(model, '127.0.0.1', 8888, args.startup_timeout)
            print('Port 8888 is listening. The first prediction may still require model warm-up.', flush=True)
        dashboard = launch(['-m', 'streamlit', 'run', str(ROOT/'app.py'),
                            '--server.address', '127.0.0.1', '--server.port', str(args.port)], env)
        wait_for_port(dashboard, '127.0.0.1', args.port, args.startup_timeout)
        print(f'LifeLine: http://localhost:{args.port} — Ctrl+C stops processes started here.', flush=True)
        while dashboard.poll() is None:
            if model is not None and model.poll() is not None:
                raise RuntimeError('The model server exited. Check the model output above and restart.')
            time.sleep(1)
        return dashboard.returncode
    except KeyboardInterrupt:
        print('\nStopping LifeLine processes started by this launcher…')
        return 0
    except (RuntimeError, OSError, ValueError) as exc:
        print(f'Startup failed: {exc}', file=sys.stderr)
        return 1
    finally:
        stop(dashboard)
        stop(model)


if __name__ == '__main__':
    # Prefer the repository environment even when called with system Python.
    venv_python = ROOT/'.venv'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if venv_python.exists() and Path(sys.prefix).resolve() != (ROOT/'.venv').resolve():
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.exit(main())
