# LifeLine | B2B Retention Intelligence

LifeLine is a Streamlit dashboard backed by a fine-tuned **Unsloth Qwen3.5-2B Decision model**. It predicts whether a customer will cancel within 90 days. The dashboard includes account probabilities, risk tiers, customer segments, and probability-weighted monthly revenue exposure. An optional Unsloth chat model suggests next steps for individual accounts.

## Hosted demo on TrueNAS

LifeLine runs as a custom Docker app on Andy's TrueNAS SCALE server. The image installs `requirements.txt` and packages the Streamlit app, synthetic datasets, and saved churn scores. Streamlit listens on port `8501` in the container. Tailscale Funnel forwards public HTTPS traffic on port `8443` to the app through TrueNAS's loopback port `30502`.

The Tailscale device name changed to `lifeline`. Open the [hosted LifeLine dashboard](https://lifeline.tailf6f4a8.ts.net:8443/).

When you select **Get suggestions** in an account profile, LifeLine requests retention next steps from a separate Unsloth chat model on the same server. The dashboard can use a saved churn score during this request. The hosted test confirmed a successful live suggestion request in Unsloth's logs. Model settings and API keys are loaded from the server-side `.env` file.

## Quick start — existing setup

From the repository folder:

```bash
./start.sh
```

Alternatively: `.venv/bin/python start.py`. This downloads missing model files from Hugging Face, then starts `start_model.py` and the Streamlit dashboard. A complete local model is reused without any download. It uses `.venv` automatically and looks for Unsloth in `PATH` or `~/.local/bin`. If the preferred model port is busy, LifeLine starts its model on a free local port and connects the dashboard to it. Open [LifeLine](http://localhost:8501).

Keep this terminal open. **Ctrl+C** stops the model and dashboard started by this script. If a dashboard already occupies port 8501, use it or select another port with `./start.sh --port 8502`. The launcher checks that server ports open; this is not a model-inference readiness check. The first prediction may still need time to warm up.

## First-time setup for groupmates

### 1. Clone and install dashboard dependencies

Use **Python 3.11** for the closest match to the working project environment. The shell commands below are for macOS, Linux, or WSL.

```bash
git clone https://github.com/AndyZheng0/lifeline.git
cd lifeline
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Do not copy Andrew's virtual environment to another computer. `requirements.txt` covers the dashboard, Decision API client, tests, and the existing evaluation script. **Unsloth Studio is a separate runtime** and is intentionally not installed into the dashboard environment.

### 2. Choose saved predictions or live inference

**Dashboard with saved predictions:**

```bash
./start.sh --dashboard-only
```

This works without model weights, Unsloth Studio, or an API key. The repository includes 1,500 actual saved model predictions in `data/lifeline_predictions.csv`. Select **Dataset split → Test** to view the fully scored test cohort. Saved results are labeled **Saved model_eval.py output**. New live requests require the API setup below.

**Dashboard plus local model:**

1. Install [Unsloth Studio using its official setup instructions](https://unsloth.ai/docs/new/studio/install) in its own environment. Ensure the `unsloth` CLI is available in `PATH` or `~/.local/bin`.
2. The first normal startup automatically downloads [amaust/Qwen3.5-2b-customer-churn-decision](https://huggingface.co/amaust/Qwen3.5-2b-customer-churn-decision) into the existing model subfolder under this repository's `models/` directory. Allow roughly 4.3 GiB of disk space plus temporary download space. Existing complete models are reused. See [models/README.md](models/README.md) for the path and optional `HF_TOKEN` authentication.
3. Set your own Unsloth Studio API key in `.env`:

   ```dotenv
   UNSLOTH_BASE_URL=http://127.0.0.1:8888
   unsloth_key=YOUR_OWN_UNSLOTH_API_KEY
   UNSLOTH_TIMEOUT_SECONDS=120
   ```

   Use `UNSLOTH_BASE_URL` to choose a preferred local port. If that port is busy, the launcher uses the selected free port for the dashboard connection during this run.

4. Check the local files/dependencies, then launch both services:

   ```bash
   ./start.sh --check
   ./start.sh
   ```

The existing model launcher requests the GPU device. Your machine needs a compatible Unsloth Decision inference runtime and sufficient memory for this model. The working Studio environment uses **Unsloth 2026.11.12, unsloth-zoo 2026.11.12, PyTorch 2.13.0, and Transformers 5.5.4**. These are a reference for matching the existing setup, not a platform-independent installation recipe. Only missing/incomplete checkpoint files are downloaded automatically. The startup script does not install or upgrade Unsloth, retrain the model, or refresh a complete local checkpoint. The download finishes before the server-startup timeout begins.

The dashboard adapter accepts `UNSLOTH_API_KEY` as an alternative to `unsloth_key`, with the uppercase key taking precedence. Use `unsloth_key` if you also run the unchanged `model_eval.py`, which expects that name. Never commit `.env` or share a personal key in Git. Environment variables override `.env`.

### 3. Request live predictions

With the server running, optionally verify three accounts from a terminal:

```bash
.venv/bin/python model_api.py --rows 3
```

In the dashboard sidebar, open **Model predictions**, choose your batch size, and click **Request model predictions**. Portfolio filters determine which accounts are requested; search an ID for a single-account demo. Enable **Refresh already scored accounts** to replace saved scores with new API responses. The default batch size is 25; use 1–3 accounts for an initial check.

Ordinary navigation, filtering, and threshold changes reuse session predictions. Each completed result updates progress. If a later request fails, completed results remain available and the next request resumes. Live results are labeled **Live Decision API**. Export the account table if you want to preserve new scores outside the current browser session; the dashboard does not overwrite the evaluation CSV.

## Account suggestions with Unsloth

Load a text-generating chat model in Unsloth Studio and configure these server-side settings in LifeLine's .env:

    UNSLOTH_CHAT_URL=http://<unsloth-host>:<port>
    UNSLOTH_CHAT_MODEL=<exact chat model ID>
    UNSLOTH_CHAT_API_KEY=<Unsloth Studio API key>

Use a URL reachable from the machine running Streamlit. The authenticated /v1/models endpoint lists model IDs. The suggestions request uses /v1/chat/completions. These settings can point to a different Unsloth instance from the churn Decision API.

In **Accounts**, open a customer profile and select **Get suggestions** under **Next steps**. LifeLine builds distinct steps from the account’s observed measurements. Unsloth prioritizes those steps using the available measurements and the existing churn score, when present. If Unsloth returns an invalid ranking, LifeLine shows the verified steps in their default order. Suggestions also work on unscored accounts and when the dashboard uses saved scores. Review the steps before following up.

## Startup options and troubleshooting

| Command | Purpose |
| --- | --- |
| `./start.sh` | Download missing model files, then start the model and dashboard, choosing a free model port if needed. |
| `./start.sh --dashboard-only` | Start only Streamlit; use saved results or an independently managed API. |
| `./start.sh --check` | Check local setup without downloads or services; report if startup needs to download the model. |
| `./start.sh --dashboard-only --check` | Check the setup needed for saved-result viewing. |
| `./start.sh --port 8502` | Use a different dashboard port. |
| `./start.sh --startup-timeout 900` | Allow more time for server startup. |

- **Missing/incomplete model:** run `./start.sh` to download or resume the exact trained checkpoint. `./start.sh --check` reports what is needed without downloading. For a download-only command, run `.venv/bin/python model_download.py`.
- **Download access error:** verify the Hugging Face repository is accessible. For private/gated access, set `HF_TOKEN` in `.env` or log in using the Hugging Face CLI. Retry startup to resume; no model server starts until required files pass validation.
- **CLI not found:** install/activate the separate Studio runtime or add its executable directory to `PATH`.
- **Authentication error:** check `.env` against your Studio API key.
- **Prediction timeout:** wait for model loading, inspect server output, then increase `UNSLOTH_TIMEOUT_SECONDS` if necessary. This is separate from the launcher's startup timeout.
- **Port already in use:** reuse the existing service or choose another dashboard port. The launcher does not stop unrelated processes.
- **Remote API:** `127.0.0.1` means the computer running Streamlit. To use a separately managed server, configure its base URL and use `--dashboard-only`. The combined launcher is for the existing local model on port 8888.

The original commands still work independently:

```bash
python start_model.py
# In another activated terminal:
python -m streamlit run app.py
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `start.sh`, `start.py` | Combined startup and local setup checks. |
| `start_model.py` | Unsloth model launcher, with first-run download support. |
| `model_download.py` | Reuse, download, and validate the trained Hugging Face checkpoint. |
| `app.py`, `pages/` | Dashboard entry point and pages. |
| `components.py`, `theme.py` | Existing UI components and styling. |
| `data_loader.py`, `analytics.py` | Data loading, derived metrics, and observed signals. |
| `integrations.py`, `model_api.py` | Prediction validation, saved results, and live Decision API adapter. |
| `model_eval.py` | Original model evaluation script; writes the saved prediction CSV. |
| `data/lifeline_*.csv` | Current B2B train/validation/test data and saved predictions. |
| `data/lifeline_validation_decision.jsonl` | Decision-format validation examples used by the contract tests. |
| `data/DATA_DICTIONARY.md` | Dataset definitions and interpretation. |
| `data/archive/` | Preserved older B2C inputs; unused by the current dashboard/model. |
| `models/README.md`, `models/manifest.json` | Hugging Face download instructions and expected file sizes. |
| `test_dashboard.py`, `test_start.py`, `test_model_download.py` | Offline integration and launcher tests. |

The original data contain **10,000 accounts**: 7,000 train, 1,500 validation, and 1,500 test. Snapshot: December 31, 2025; outcome window: January–March 2026. These are synthetic data. Unscored accounts remain visible with missing probabilities. Prediction metrics cover only scored accounts, so partial coverage is not a full-portfolio forecast. Historical churn and operational signals are labeled separately from predictions.

## Model contract

The request path is `app.py → data_loader.model_input → integrations.get_churn_predictions → model_api.get_churn_predictions → TypeSafeClient.system_one → /v1/systemone`.

Inputs use the 18 original feature names and order from the Decision examples, including `subscription_start_date`, with missing values represented as `Unknown`. Customer IDs are join keys, not model inputs. Outcomes, cancellation reasons/dates, split metadata, and derived dashboard fields are excluded from inference.

The adapter reads `response.choices["churn"].probabilities["1"]` and returns `customer_id` plus a finite `churn_probability` between 0 and 1. Risk tiers use adjustable demonstration thresholds (25% and 50% by default). Expected MRR exposure is probability multiplied by monthly plan cost, not a claim of realized loss or cumulative 90-day loss. No labels, random scores, or alternate models replace failed predictions.

Saved outputs are accepted only when their IDs and feature values match current data. **Clear model outputs** clears the session; a new session reloads the original evaluation file. Source-file/config changes invalidate session scores. If the served model changes without a file/config change, clear outputs or enable refresh manually. Model evaluation is separate from integration testing; do not tune on test outcomes.

## Tests

```bash
.venv/bin/python -m unittest -v test_dashboard test_start test_model_download
```

Tests use offline API fixtures and mocked process management. They cover payload/schema compatibility, saved predictions, partial scoring, batch failures/resume, UI display, and startup/shutdown behavior. They do not train, launch the GPU model, or certify model accuracy. Use `python model_api.py --rows 3` for a fresh live smoke test.

## Preparing the group push

The Git repository includes source, dependencies, docs, current data, saved predictions, and archived inputs. `.gitignore` excludes API keys, virtual environments, OS files, logs, and the trained model directory. The model remains intact locally; groupmates automatically download it from Hugging Face on first startup.

From the repository root, review and then commit/push your changes:

```bash
git status --short
git add .
git diff --cached --stat
git commit -m "Prepare Lifeline dashboard and model startup for group setup"
git push
```

The largest model weight file is 4,548,221,953 bytes. It cannot be included in a normal GitHub push; see [GitHub's large-file documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). Git LFS also has [plan-dependent per-file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage), so LFS is not assumed to be available for this checkpoint. The startup scripts download the checkpoint from Hugging Face instead.
