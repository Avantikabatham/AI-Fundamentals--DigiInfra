import numpy as np
from seg_augmentation import SegmentationAugmenter, class_distribution
from PIL import Image


def test_preserve_shape_and_labels():
    img = Image.new('RGB', (128, 128), color=(0, 0, 0))
    mask = Image.new('L', (128, 128), color=0)
    aug = SegmentationAugmenter(img, mask)
    a_img, a_mask = aug.augment_once(crop_size=(128, 128))
    assert a_img.shape[:2] == a_mask.shape
    assert a_mask.dtype == np.uint8 or np.issubdtype(type(a_mask.flatten()[0]), np.integer)


def test_augment_batch_count():
    img = Image.new('RGB', (128, 128), color=(0, 0, 0))
    mask = Image.new('L', (128, 128), color=0)
    aug = SegmentationAugmenter(img, mask)
    outs = aug.augment_batch(n_augmentations=5, crop_size=(128, 128))
    assert len(outs) == 5


def test_reproducible_with_seed():
    img = Image.new('RGB', (256, 256), color=(123, 123, 123))
    mask = Image.new('L', (256, 256), color=0)
    a1 = SegmentationAugmenter(img, mask, seed=123)
    a2 = SegmentationAugmenter(img, mask, seed=123)
    out1 = a1.augment_batch(n_augmentations=3, crop_size=(256, 256))
    out2 = a2.augment_batch(n_augmentations=3, crop_size=(256, 256))
    for ((i1, m1), (i2, m2)) in zip(out1, out2):
        assert np.array_equal(i1, i2)
        assert np.array_equal(m1, m2)
