import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


path = Path(__file__).parents[1] / "ComfyUI-OmniXPU" / "nodes" / "minimax_sage.py"
spec = importlib.util.spec_from_file_location("minimax_sage_node", path)
node = importlib.util.module_from_spec(spec)


class FakeDiT:
    pass


class FakeModel:
    def __init__(self):
        self.dit = FakeDiT()
        self.object_patches = {}
        self.model_options = {"transformer_options": {"existing": 3}}

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return self.dit

    def clone(self):
        clone = copy.copy(self)
        clone.model_options = copy.deepcopy(self.model_options)
        return clone


class SwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            spec.loader.exec_module(node)
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith("comfy"):
                raise unittest.SkipTest("ComfyUI test runtime is unavailable")
            raise

    def setUp(self):
        self.model = FakeModel()
        self.switch = node.OmniXPUMiniMaxSage()
        self.dit_type = patch.object(node.minimax_model, "MiniMaxH3Model", FakeDiT)
        self.dit_type.start()
        self.addCleanup(self.dit_type.stop)

    def test_on_and_off_clone_model_without_global_mutation(self):
        installed_attention = Mock()
        installed_attention._omnixpu_minimax_sage_prepare = Mock()
        with patch.object(node.minimax_model, "optimized_attention", installed_attention):
            on, = self.switch.apply(self.model, True)
            off, = self.switch.apply(self.model, False)
        self.assertNotIn("omnixpu_minimax_sage", self.model.model_options["transformer_options"])
        self.assertEqual(on.model_options["transformer_options"], {
            "existing": 3, "omnixpu_minimax_sage": True,
        })
        self.assertEqual(off.model_options["transformer_options"], {
            "existing": 3, "omnixpu_minimax_sage": False,
        })

    def test_missing_backend_fails_when_enabled(self):
        with patch.object(node.minimax_model, "optimized_attention", lambda: None):
            with self.assertRaisesRegex(RuntimeError, "adapter is unavailable"):
                self.switch.apply(self.model, True)
            self.switch.apply(self.model, False)

    def test_backend_is_prepared_only_when_enabled(self):
        prepare = Mock(side_effect=RuntimeError("backend unavailable"))
        installed_attention = Mock()
        installed_attention._omnixpu_minimax_sage_prepare = prepare
        with patch.object(node.minimax_model, "optimized_attention", installed_attention):
            self.switch.apply(self.model, False)
            prepare.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
                self.switch.apply(self.model, True)
            prepare.assert_called_once_with()

    def test_rejects_non_minimax_and_sp_models(self):
        self.model.dit = object()
        with self.assertRaisesRegex(ValueError, "requires a MiniMax"):
            self.switch.apply(self.model, False)
        self.model.dit = FakeDiT()
        self.model.object_patches["diffusion_model._forward"] = object()
        with self.assertRaisesRegex(ValueError, "single-GPU"):
            self.switch.apply(self.model, False)


if __name__ == "__main__":
    unittest.main()
