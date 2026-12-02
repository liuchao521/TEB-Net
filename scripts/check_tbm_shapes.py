"""Execute the four TBM stages from the review response at the manuscript dimensions."""
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.TEB_Net.teb_net_reconstructed import TBM


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    for stage, (size, channels) in enumerate(zip((128, 64, 32, 16), (96, 192, 384, 768)), 1):
        x = torch.randn(1, size, size, channels)
        tbm = TBM(channels)
        z = nn.LayerNorm(channels, eps=1e-6)(x)
        u = z.permute(0, 3, 1, 2)
        cd, rd = tbm.central(u), tbm.radial(u)
        joint = cd * rd
        residual = joint.permute(0, 2, 3, 1)
        output = z + residual
        torch.testing.assert_close(output, tbm(z))
        print(f"Stage {stage}", {k: tuple(v.shape) for k, v in [
            ("input", x), ("normalized", z), ("BCHW", u), ("central", cd), ("radial", rd),
            ("product", joint), ("BHWC", residual), ("output", output)]})


if __name__ == "__main__":
    main()
