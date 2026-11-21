class NoOpTableRecognizer:
    """Placeholder adapter; returns no tables until a TSR model is integrated."""

    def recognize(self, image, region_bbox=None):
        return []
