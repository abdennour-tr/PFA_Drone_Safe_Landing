import unittest
import torch
import numpy as np
import os
import sys

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.colormap import rgb_to_label, label_to_rgb, COLOR_PALETTE
from src.models.attention_unet import AttentionUNet
from src.models.unet_plusplus import UNetPlusPlus
from src.training.losses import CombinedLoss
from src.deployment.landing_zone import identify_safe_landing_zone

class TestPipeline(unittest.TestCase):
    def test_colormap_conversions(self):
        """Test RGB-to-label and label-to-RGB mappings."""
        # 1. Unlabeled (0, 0, 0) -> 0
        rgb = np.zeros((1, 1, 3), dtype=np.uint8)
        lbl = rgb_to_label(rgb)
        self.assertEqual(lbl[0, 0], 0)
        
        # 2. Paved Area (128, 64, 128) -> 1
        rgb = np.array([[[128, 64, 128]]], dtype=np.uint8)
        lbl = rgb_to_label(rgb)
        self.assertEqual(lbl[0, 0], 1)
        
        # 3. Label -> RGB
        back_rgb = label_to_rgb(np.array([[1]]))
        self.assertTrue(np.all(back_rgb[0, 0] == [128, 64, 128]))

    def test_attention_unet_shape(self):
        """Verify Attention U-Net output shapes under both train and eval modes."""
        model = AttentionUNet(num_classes=24, deep_supervision=True)
        dummy_input = torch.randn(1, 3, 256, 256)
        
        # Eval mode -> single output tensor
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        self.assertEqual(output.shape, (1, 24, 256, 256))
        
        # Train mode -> list of output tensors for Deep Supervision
        model.train()
        outputs = model(dummy_input)
        self.assertTrue(isinstance(outputs, list))
        self.assertEqual(len(outputs), 4) # Main + 3 aux outputs
        self.assertEqual(outputs[0].shape, (1, 24, 256, 256))

    def test_unet_plusplus_shape(self):
        """Verify UNet++ output shapes under both train and eval modes."""
        # SMP needs to be importable
        try:
            model = UNetPlusPlus(num_classes=24, deep_supervision=True)
            dummy_input = torch.randn(1, 3, 256, 256)
            
            # Eval mode -> single output tensor
            model.eval()
            with torch.no_grad():
                output = model(dummy_input)
            self.assertEqual(output.shape, (1, 24, 256, 256))
            
            # Train mode -> list of output tensors for Deep Supervision
            model.train()
            outputs = model(dummy_input)
            self.assertTrue(isinstance(outputs, list))
            self.assertEqual(len(outputs), 4) # Main + 3 aux outputs
            self.assertEqual(outputs[0].shape, (1, 24, 256, 256))
        except ImportError:
            self.skipTest("segmentation_models_pytorch not installed yet.")

    def test_combined_loss(self):
        """Check combined Dice + CE loss outputs non-negative scalar."""
        loss_fn = CombinedLoss(ce_weight=0.5, dice_weight=0.5)
        logits = torch.randn(2, 24, 64, 64, requires_grad=True)
        targets = torch.randint(0, 24, (2, 64, 64))
        
        loss = loss_fn(logits, targets)
        self.assertTrue(loss.item() >= 0)
        self.assertEqual(loss.ndim, 0)
        
        # Verify gradients propagate
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_landing_zone_algorithm(self):
        """Verify that Distance Transform successfully locates a synthetic circular safe area."""
        # Create a synthetic probability map of shape (24, 100, 100)
        # We fill the region at center (50, 50) and radius 15 with safe class 'grass' (index 3)
        # All other pixels belong to class 'wall' (index 10)
        probs = np.zeros((24, 100, 100), dtype=np.float32)
        # Background obstacle probabilities
        probs[10, :, :] = 1.0 
        
        # Overwrite a circle with safe class probabilities
        y, x = np.ogrid[:100, :100]
        mask = (x - 50)**2 + (y - 50)**2 <= 15**2
        probs[10, mask] = 0.0
        probs[3, mask] = 1.0 # Class 3 is grass (safe)
        
        # Safe classes are paved-area (1) and grass (3)
        config = {
            "landing_zone": {
                "safe_classes": ["paved-area", "grass"],
                "critical_obstacles": ["person"],
                "min_radius_px": 5,
                "obstacle_penalty_weight": 1.0
            }
        }
        
        lz_info = identify_safe_landing_zone(probs, config)
        
        # The center should be located very close to (50, 50)
        self.assertAlmostEqual(lz_info["center_x"], 50.0, delta=1.0)
        self.assertAlmostEqual(lz_info["center_y"], 50.0, delta=1.0)
        
        # The radius should be approximately 15 pixels
        self.assertAlmostEqual(lz_info["radius"], 15.0, delta=2.0)
        self.assertTrue(lz_info["safe_score"] > 0)
        self.assertTrue(lz_info["confidence"] > 0)

if __name__ == "__main__":
    unittest.main()
