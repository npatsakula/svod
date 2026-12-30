import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


def load_script():
    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})
    torch.dtype = type("dtype", (), {})
    torch.float16 = object()
    safetensors = types.ModuleType("safetensors")
    safetensors_torch = types.ModuleType("safetensors.torch")
    safetensors_torch.load_file = lambda _path: {}
    safetensors_torch.save_file = lambda *_args: None
    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.hf_hub_download = lambda *_args, **_kwargs: None
    modules = {
        "omegaconf": types.ModuleType("omegaconf"),
        "torch": torch,
        "huggingface_hub": huggingface_hub,
        "safetensors": safetensors,
        "safetensors.torch": safetensors_torch,
    }
    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("generate_gigaam_golden", Path(__file__).with_name("generate_gigaam_golden.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class SnapshotTest(unittest.TestCase):
    def check_files(self, decodings, expected):
        module = load_script()
        with tempfile.TemporaryDirectory() as directory:
            snap = Path(directory)
            (snap / "config.json").write_text(json.dumps({"cfg": {"decodings": decodings}}))
            calls = []

            def download(repo, filename, revision):
                calls.append((repo, filename, revision))
                return str(snap / filename)

            with mock.patch.object(module, "hf_hub_download", side_effect=download):
                self.assertEqual(module.snapshot("repo", "pinned"), snap)
        self.assertEqual(calls, [("repo", filename, "pinned") for filename in expected])

    def test_ctc_fetches_only_base_files(self):
        self.check_files(
            {"e2e": {"model_path": None}, "raw": {"model_path": ""}},
            ["config.json", "model.safetensors", "modeling_gigaam.py"],
        )

    def test_rnnt_fetches_declared_tokenizer_basenames(self):
        self.check_files(
            {"e2e": {"model_path": "nested/e2e.model"}, "raw": {"model_path": "raw.model"}},
            ["config.json", "model.safetensors", "modeling_gigaam.py", "e2e.model", "raw.model"],
        )


if __name__ == "__main__":
    unittest.main()
