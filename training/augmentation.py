"""Shared photometric augmentation for the official RoboDojo images."""
from PIL import ImageEnhance


class SharedAugmentation:
    """Independently enable each operation; share factors/order across four views."""

    def __init__(self, probability_per_operation=0.5, brightness=(0.8, 1.5),
                 contrast=(0.7, 1.3), saturation=(0.7, 1.3), gamma=(0.8, 1.2)):
        self.probability = float(probability_per_operation)
        if not 0 <= self.probability <= 1:
            raise ValueError('probability_per_operation must be in [0, 1]')
        self.ranges = dict(brightness=brightness, contrast=contrast,
                           saturation=saturation, gamma=gamma)

    def __call__(self, images, rng):
        operations = []
        for name, bounds in self.ranges.items():
            if rng.random() < self.probability:
                operations.append((name, rng.uniform(*bounds)))
        rng.shuffle(operations)
        output = []
        for image in images:
            for name, factor in operations:
                if name == 'brightness':
                    image = ImageEnhance.Brightness(image).enhance(factor)
                elif name == 'contrast':
                    image = ImageEnhance.Contrast(image).enhance(factor)
                elif name == 'saturation':
                    image = ImageEnhance.Color(image).enhance(factor)
                elif name == 'gamma':
                    lut = [round(255 * (i / 255) ** factor) for i in range(256)]
                    image = image.point(lut * len(image.getbands()))
            output.append(image)
        return output
