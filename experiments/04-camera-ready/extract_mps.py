#!/usr/bin/env python3
"""Re-extract prompt hidden states on Apple silicon for the camera-ready analyses.

The original features (runs/features*, GPU, bf16) were not kept. Qwen3.5-4B was re-extracted
with the full model on MPS (bf16, batch size 1). The 7-8B checkpoints do not fit next to other
work in 24 GB, so this entry point delegates to extract_layerwise.py, which computes the same
hidden states one decoder layer at a time. Skywork and DeepSeek were extracted that way on CPU
in float32 (layerwise_check.txt: equivalence with a stock forward pass on Qwen3-0.6B; feature_check.txt:
agreement with the original GPU features through the training means stored in the submitted heads).
The output directory is still called runs/features-mps for all three models.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_layerwise import main  # noqa: E402

if __name__ == "__main__":
    main()
