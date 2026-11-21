from .base import LayoutRegion


class NoOpLayoutDetector:
    """Development placeholder. Returns one whole-page region; not a real detector."""

    def detect(self, image) -> list[LayoutRegion]:
        return [LayoutRegion("page", "page", (0.0, 0.0, 1.0, 1.0), 1.0, "page", 0)]
