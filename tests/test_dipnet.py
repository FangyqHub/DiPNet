"""CPU checks with synthetic inputs. No dataset or pretrained weights required."""

import tempfile
import unittest
from pathlib import Path

import torch

from dipnet import BackgroundProjector, DiPNet
from dipnet.data import projection_targets
from dipnet.losses import detection_loss, projection_loss
from dipnet.metrics import Metrics, predict
from dipnet.projector import candidate_mask, condition
from infer import load_model
from train import build_model, save_weights


class DiPNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    @torch.no_grad()
    def test_controller(self):
        model = DiPNet(gain=1.5).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_211_706)
        x = torch.rand(1, 1, 33, 47)
        out = model(x, return_aux=True)
        self.assertEqual(out["logits"].shape, x.shape)
        torch.testing.assert_close(out["logits"], model(x))
        score = out["reliability_score"]
        self.assertTrue(((0 <= score) & (score <= out["semantic_score"])).all())
        correction = out["correction_proposal"]
        self.assertTrue(((0 <= correction) & (correction <= 4)).all())
        self.assertTrue((out["feature_proposal"].abs() <= 0.5).all())
        expected = out["permission_logits"] - 1.5 * (1 - score) * correction
        torch.testing.assert_close(out["logits"], expected)

    def test_training_and_reload(self):
        images = torch.rand(2, 1, 32, 32)
        images[1].fill_(0.5)
        masks = torch.zeros_like(images)
        masks[0, :, 12:15, 17:19] = 1
        candidate = candidate_mask(images)
        self.assertEqual(candidate[1].count_nonzero(), 0)
        pseudo, region = projection_targets(images, masks)
        t = torch.tensor([0.3, 0.7])
        projector = BackgroundProjector()
        z = condition(images, candidate, t, training=True)
        loss = projection_loss(projector(z, t), images, pseudo, region, candidate)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in projector.parameters()))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            save_weights(path, projector, epoch=1, stage=1)
            model = build_model(2, path).train()
            self.assertFalse(model.projector.training)
            out = model(images, return_aux=True)
            self.assertFalse(out["base_logits"].requires_grad)
            detection_loss(out, masks).backward()
            for parameter in model.parameters():
                if parameter.requires_grad:
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                else:
                    self.assertIsNone(parameter.grad)

            save_weights(path, model, epoch=1, stage=2)
            restored = load_model(path, "cpu")
            x = images[..., :25, :29]
            result = predict(restored, x)
            self.assertEqual(result.shape, x.shape)
            torch.testing.assert_close(result, predict(model, x))

    def test_pixel_and_target_metrics(self):
        target = torch.zeros(1, 1, 8, 8)
        target[..., 2, 2] = 1
        prediction = target.clone()
        prediction[..., 2, 5] = 1
        metrics = Metrics()
        metrics.update(prediction, target)
        self.assertEqual(
            metrics.compute(),
            {"mIoU": 0.5, "nIoU": 0.5, "F1": 2 / 3, "Pd": 1.0, "Fa": 1 / 64},
        )
