"""Download missing files and start the local Decision model and dashboard."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse

from model_download import ensure_model, missing_model_files

ROOT = Path(__file__).resolve().parent
MODEL_HOST = '127.0.0.1'
DEFAULT_MODEL_PORT = 8888


def port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except (ConnectionRefusedError, TimeoutError, socket.timeout):
        return False


def choose_model_port(preferred_port, dashboard_port):
    if preferred_port != dashboard_port and not port_open(MODEL_HOST, preferred_port):
        return preferred_port

    while True:
        with socket.socket() as candidate:
            candidate.bind((MODEL_HOST, 0))
            port = candidate.getsockname()[1]
        if port != dashboard_port:
            return port


def preflight(dashboard_only=False):
    missing = [name for name in ['streamlit', 'pandas', 'numpy', 'plotly', 'dotenv', 'typesafe_sdk']
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('Missing dependencies: '+', '.join(missing)+
                           '. Run python -m pip install -r requirements.txt in your .venv.')
    from dotenv import dotenv_values
    env = {**os.environ}
    # Make the standard Studio CLI location visible to the model launcher.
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
    address = urlparse((config.get('UNSLOTH_BASE_URL') or '').strip() or
                       f'http://{MODEL_HOST}:{DEFAULT_MODEL_PORT}')
    if (address.scheme != 'http' or address.hostname not in ('localhost', MODEL_HOST)
            or address.port in (None, 0)):
        raise RuntimeError('Set UNSLOTH_BASE_URL to a local HTTP address with a port, '
                           'or use --dashboard-only for another server.')
    env['UNSLOTH_BASE_URL'] = f'http://{MODEL_HOST}:{address.port}'
    if not shutil.which('unsloth', path=env['PATH']):
        raise RuntimeError('Unsloth Studio CLI not found. Install Studio separately; see README.md.')
    if missing_model_files():
        if importlib.util.find_spec('huggingface_hub') is None:
            raise RuntimeError('Install the download dependency with python -m pip install -r requirements.txt.')
        print('Local model is missing or incomplete; normal startup will download it from Hugging Face.', flush=True)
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
    if not 1 <= args.port <= 65535 or args.startup_timeout <= 0:
        parser.error('Choose a valid dashboard port and a positive startup timeout.')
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
            preferred_port = urlparse(env.get('UNSLOTH_BASE_URL', '')).port or DEFAULT_MODEL_PORT
            model_port = choose_model_port(preferred_port, args.port)
            env['UNSLOTH_BASE_URL'] = f'http://{MODEL_HOST}:{model_port}'
            if model_port != preferred_port:
                print(f'Port {preferred_port} is unavailable for the model. Using {model_port}.', flush=True)
            # Finish the download before measuring model server startup time.
            ensure_model()
            print(f'Starting the trained model on port {model_port}. Server output follows.', flush=True)
            model = launch(['-u', str(ROOT/'start_model.py'), '--port', str(model_port)], env)
            wait_for_port(model, MODEL_HOST, model_port, args.startup_timeout)
            print(f'Port {model_port} is listening. The first prediction may still require model warm-up.',
                  flush=True)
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
