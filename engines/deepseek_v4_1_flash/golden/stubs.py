"""Text-only stand-ins for the model repo's ``image_processor`` and ``vision`` modules.

The golden runs with ``vision_n_layers = 0``, so ``model.py`` only needs these names to import.
"""

IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START = 0, 1, 2, 3


class _NoVision:
    def __init__(self, *a, **k):
        raise NotImplementedError("the usmith golden is text only (vision_n_layers must be 0)")


class ViT(_NoVision):
    pass


class Aligner(_NoVision):
    pass
