"""1 Dec: portable model paths (nadirx/config.py model_path / models / swap_base). No GPU, no real weights."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nadirx import config as C


class ModelPaths(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.c = dict(models=str(self.d))

    def test_bare_name_goes_to_models(self):
        self.assertEqual(C.model_path(self.c, "cs250_d2ns_s1500.ckpt"), str(self.d / "cs250_d2ns_s1500.ckpt"))

    def test_absolute_and_folder_paths_kept(self):
        self.assertEqual(C.model_path(self.c, "/x/y.ckpt"), "/x/y.ckpt")
        self.assertEqual(C.model_path(self.c, "sub/y.ckpt"), "sub/y.ckpt")

    def test_models_defaults_unchanged(self):
        m = C.models(self.c)
        self.assertEqual(m["s250"], str(self.d / "minima_loftr_ft_s250.ckpt"))
        self.assertEqual(m["maplora"], str(self.d / "maplora_ckpt.pt"))

    def test_models_bare_override_and_none(self):
        m = C.models(dict(self.c, s250="cs250_d2ns_s1500.ckpt", maplora="none", boq_ckpt="/abs/boq.pt"))
        self.assertEqual(m["s250"], str(self.d / "cs250_d2ns_s1500.ckpt"))
        self.assertEqual(m["maplora"], "none")
        self.assertEqual(m["boq_ckpt"], "/abs/boq.pt")

    def test_swap_base(self):
        with mock.patch.dict(os.environ, {"NADIR_SWAP_BASE": "minima_loftr_ft_s250.ckpt"}):
            self.assertEqual(C.swap_base(self.c), str(self.d / "minima_loftr_ft_s250.ckpt"))
        with mock.patch.dict(os.environ, {"NADIR_SWAP_BASE": "/abs/s250.ckpt"}):
            self.assertEqual(C.swap_base(self.c), "/abs/s250.ckpt")
        env = {k: v for k, v in os.environ.items() if k != "NADIR_SWAP_BASE"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(C, "SWAP_BASE_PARAM", str(self.d / "absent.ckpt")):
            self.assertIsNone(C.swap_base(self.c))                       # no file anywhere: leave match_minima's default alone
            (self.d / "minima_loftr_ft_s250.ckpt").write_bytes(b"x")
            self.assertEqual(C.swap_base(self.c), str(self.d / "minima_loftr_ft_s250.ckpt"))

    def test_offline_dino_requires_packaged_repo_and_weights(self):
        from coarse.rankers.dino_tokens import Dino

        with mock.patch.dict(os.environ, {"NADIR_OFFLINE": "1"}), \
             mock.patch("torch.hub.get_dir", return_value=str(self.d)), mock.patch("torch.hub.load") as load:
            with self.assertRaisesRegex(FileNotFoundError, "hubconf.py"):
                Dino("dinov2_vitb14", ["v9"], "cpu")
            repo = self.d / "facebookresearch_dinov2_main"
            repo.mkdir()
            (repo / "hubconf.py").touch()
            with self.assertRaisesRegex(FileNotFoundError, "dinov2_vitb14_pretrain.pth"):
                Dino("dinov2_vitb14", ["v9"], "cpu")
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
