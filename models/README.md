# Trained Decision model — automatic download

On first normal startup, LifeLine downloads [amaust/Qwen3.5-2b-customer-churn-decision](https://huggingface.co/amaust/Qwen3.5-2b-customer-churn-decision) from Hugging Face into:

```text
models/unsloth_Qwen3.5-2B__project-qwen3.5-customer-churn-new_1796002959/
```

This is inside the repository, not the filesystem root `/models`. The existing folder name is preserved so working installations reuse their current files. The model is the trained Qwen3.5-2B Decision checkpoint, including its Decision head, tokenizer and configuration files.

```bash
./start.sh                     # Download if needed, then start model + dashboard
python start_model.py          # Download if needed, then start only the model
python model_download.py       # Download/validate only
./start.sh --check             # Report local readiness; never download
./start.sh --dashboard-only    # View saved results without downloading a model
```

Use the project virtual environment for the Python commands. Install `requirements.txt` first; it includes `huggingface-hub`. Full startup still requires the separately installed Unsloth Studio runtime and API key described in the root README.

A complete local model is reused offline. Missing files or size mismatches trigger a download; an interrupted download can be resumed by rerunning startup. Files are checked against `manifest.json` before the model is launched. This detects missing or incomplete files but is not a cryptographic integrity check. If the hosted checkpoint changes, update the manifest deliberately to match that export; complete local models are never updated automatically.

Allow roughly 4.3 GiB plus temporary download space. Binaries and Hugging Face download metadata remain ignored by Git. Cloning the repository downloads the code and manifest; normal startup fetches the weights separately.

If the repository requires authentication, set `HF_TOKEN` in the project `.env` or authenticate with the Hugging Face CLI. This token is separate from `unsloth_key`. Do not commit either token. Hugging Face's [download documentation](https://huggingface.co/docs/huggingface_hub/guides/download) describes the download/cache behavior.
