"""Train the article three-branch TEB-Net with validated cohort/config."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_teb_reconstructed import main


if __name__ == "__main__":
    raise SystemExit(main())
