# Trained Decision model — group setup

The working model is **unsloth/Qwen3.5-2B**, fine-tuned for LifeLine 90-day churn prediction. Its complete exported folder must be placed here:

```text
models/unsloth_Qwen3.5-2B__project-qwen3.5-customer-churn-new_1796002959/
```

Get this folder directly from Andrew using your group's file-transfer service. Copy the **entire folder**, not only the main `.safetensors` file: the Decision head, tokenizer, processor, index, configuration, and license files are all part of the export. Do not rename files, change the model, or retrain it.

The export is roughly 4.3 GiB. The largest weight file alone is 4,548,221,953 bytes. Model binaries are excluded from normal Git pushes. A fresh clone includes these instructions and `manifest.json`, but **does not include the model itself**.

After copying the folder and configuring your environment/API key:

```bash
./start.sh --check
./start.sh
```

The setup check compares required files and sizes to `manifest.json`; it detects missing or incomplete copies but is not a cryptographic integrity check. For the GPU runtime and API setup, see the root README. The manifest describes the existing export without modifying it.

Without the model, groupmates can still run `./start.sh --dashboard-only` and view the included 1,500 saved model predictions. Live inference requires the complete model and a compatible Unsloth Studio installation.
