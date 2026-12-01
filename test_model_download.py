"""Offline download tests: temporary fixtures, no real weights or network."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import model_download as download


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.model=self.root/'checkpoint'
        self.manifest=self.root/'manifest.json'
        self.manifest.write_text(json.dumps({'files':[
            {'path':'config.json','bytes':2},
            {'path':'weights.safetensors','bytes':3},
        ]}))
        for name,value in [('ROOT',self.root),('MODEL_DIR',self.model),('MANIFEST_PATH',self.manifest)]:
            p=patch.object(download,name,value);p.start();self.addCleanup(p.stop)
        p=patch('huggingface_hub.snapshot_download')
        self.fetch=p.start();self.addCleanup(p.stop)

    def complete(self,**kwargs):
        self.model.mkdir(exist_ok=True)
        (self.model/'config.json').write_bytes(b'{}')
        (self.model/'weights.safetensors').write_bytes(b'abc')

    def test_existing_complete_model_never_contacts_hub(self):
        self.complete()
        self.assertEqual(download.ensure_model(),self.model)
        self.fetch.assert_not_called()

    def test_first_run_downloads_correct_repo_into_models(self):
        self.fetch.side_effect=self.complete
        self.assertEqual(download.ensure_model(),self.model)
        self.assertEqual(self.fetch.call_args.kwargs['repo_id'],
                         'amaust/Qwen3.5-2b-customer-churn-decision')
        self.assertEqual(self.fetch.call_args.kwargs['local_dir'],str(self.model))
        download.ensure_model()
        self.assertEqual(self.fetch.call_count,1)

    def test_existing_empty_or_truncated_folder_is_not_ready(self):
        self.complete()
        (self.model/'weights.safetensors').write_bytes(b'a')
        self.fetch.side_effect=self.complete
        download.ensure_model()
        self.fetch.assert_called_once()

    def test_failed_download_can_be_retried(self):
        self.model.mkdir()
        (self.model/'config.json').write_bytes(b'{}')
        self.fetch.side_effect=OSError('interrupted')
        with self.assertRaisesRegex(RuntimeError,'resume'):
            download.ensure_model()
        self.assertEqual((self.model/'config.json').read_bytes(),b'{}')
        self.fetch.side_effect=self.complete
        self.assertEqual(download.ensure_model(),self.model)

    def test_incomplete_download_is_rejected(self):
        self.fetch.return_value=str(self.model)
        with self.assertRaisesRegex(RuntimeError,'manifest.json'):
            download.ensure_model()

    def test_token_from_project_env_is_passed_to_hub(self):
        self.fetch.side_effect=self.complete
        with patch.object(download,'dotenv_values',return_value={'HF_TOKEN':'test-only'}), \
             patch.dict(download.os.environ,{},clear=True):
            download.ensure_model()
        self.assertEqual(self.fetch.call_args.kwargs['token'],'test-only')


if __name__=='__main__':
    unittest.main()
