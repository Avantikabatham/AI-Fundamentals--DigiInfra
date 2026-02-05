"""
seg_augmentation.py
SegmentationAugmenter class for semantic segmentation augmentation pipeline.
"""
from PIL import Image, ImageEnhance
import numpy as np
import random
from scipy import ndimage
import matplotlib.pyplot as plt


class SegmentationAugmenter:
    """Data augmentation for semantic segmentation.
    CRITICAL: Image and mask must undergo IDENTICAL transformations!
    """

    def __init__(self, image, mask, seed=None, rng=None):
        """
        image: HxWx3 uint8 numpy array or PIL.Image
        mask: HxW int numpy array or PIL.Image (mode 'L' or 'P') where values are class ids
        seed: optional int seed for deterministic randomness
        rng: optional numpy RandomState to use for randomness
        """
        if isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))
        if isinstance(mask, Image.Image):
            mask = np.array(mask)
        assert image.ndim == 3 and image.shape[2] == 3, "image must be HxWx3"
        assert mask.ndim == 2, "mask must be HxW"
        # if sizes mismatch, resize mask to image size using nearest neighbor
        if image.shape[0] != mask.shape[0] or image.shape[1] != mask.shape[1]:
            pil_mask = Image.fromarray(mask)
            pil_mask = pil_mask.resize((image.shape[1], image.shape[0]), resample=Image.NEAREST)
            mask = np.array(pil_mask)
            print(f"[SegmentationAugmenter] Resized mask from {mask.shape} to image size {image.shape[:2]}")

        self.image = image.copy()
        self.mask = mask.copy()
        self.h, self.w = mask.shape

        # RNG for deterministic behavior (numpy RandomState recommended)
        if rng is not None:
            self._rng = rng
        else:
            self._rng = np.random.RandomState(seed) if seed is not None else None

    @classmethod
    def from_paths(cls, image_path, mask_path, seed=None, rng=None):
        img = Image.open(image_path).convert("RGB")
        m = Image.open(mask_path)
        return cls(np.array(img), np.array(m), seed=seed, rng=rng)

    def random_flip(self, horizontal=True, vertical=False):
        img = self.image.copy()
        m = self.mask.copy()
        if self._rng is not None:
            do_h = horizontal and (self._rng.rand() < 0.5)
            do_v = vertical and (self._rng.rand() < 0.5)
        else:
            do_h = horizontal and (random.random() < 0.5)
            do_v = vertical and (random.random() < 0.5)
        if do_h:
            img = np.fliplr(img)
            m = np.fliplr(m)
        if do_v:
            img = np.flipud(img)
            m = np.flipud(m)
        return img.copy(), m.copy()

    def random_rotation(self, max_angle=30):
        if self._rng is not None:
            angle = self._rng.uniform(-max_angle, max_angle)
        else:
            angle = random.uniform(-max_angle, max_angle)
        pil_img = Image.fromarray(self.image)
        pil_mask = Image.fromarray(self.mask)
        # rotate without expanding to keep same size, nearest for mask
        img_rot = pil_img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))
        mask_rot = pil_mask.rotate(angle, resample=Image.NEAREST, expand=False, fillcolor=0)
        return np.array(img_rot), np.array(mask_rot)

    def random_crop(self, crop_size):
        if isinstance(crop_size, int):
            ch, cw = crop_size, crop_size
        else:
            ch, cw = crop_size
        if ch > self.h or cw > self.w:
            # pad if necessary
            pad_h = max(0, ch - self.h)
            pad_w = max(0, cw - self.w)
            img = np.pad(self.image, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
            mask = np.pad(self.mask, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            H, W = img.shape[:2]
        else:
            img = self.image
            mask = self.mask
            H, W = self.h, self.w

        if self._rng is not None:
            top = int(self._rng.randint(0, H - ch + 1))
            left = int(self._rng.randint(0, W - cw + 1))
        else:
            top = random.randint(0, H - ch)
            left = random.randint(0, W - cw)
        img_c = img[top:top + ch, left:left + cw]
        mask_c = mask[top:top + ch, left:left + cw]
        return img_c.copy(), mask_c.copy()

    def color_jitter(self, brightness=0.2, contrast=0.2, saturation=0.2):
        pil_img = Image.fromarray(self.image)
        # brightness
        if brightness > 0:
            b = (self._rng.uniform(max(0, 1 - brightness), 1 + brightness)
                 if self._rng is not None else random.uniform(max(0, 1 - brightness), 1 + brightness))
            pil_img = ImageEnhance.Brightness(pil_img).enhance(b)
        if contrast > 0:
            c = (self._rng.uniform(max(0, 1 - contrast), 1 + contrast)
                 if self._rng is not None else random.uniform(max(0, 1 - contrast), 1 + contrast))
            pil_img = ImageEnhance.Contrast(pil_img).enhance(c)
        if saturation > 0:
            s = (self._rng.uniform(max(0, 1 - saturation), 1 + saturation)
                 if self._rng is not None else random.uniform(max(0, 1 - saturation), 1 + saturation))
            pil_img = ImageEnhance.Color(pil_img).enhance(s)
        return np.array(pil_img), self.mask.copy()

    def add_gaussian_noise(self, mean=0, std=10):
        img = self.image.astype(np.float32)
        if self._rng is not None:
            noise = self._rng.normal(mean, std, img.shape)
        else:
            noise = np.random.normal(mean, std, img.shape)
        img_n = img + noise
        img_n = np.clip(img_n, 0, 255).astype(np.uint8)
        return img_n, self.mask.copy()

    def elastic_deformation(self, alpha=20, sigma=3, random_state=None):
        """Apply elastic deformation to image and mask. Based on Simard et al.
        alpha : scaling factor (int or tuple)
        sigma : smoothing factor
        """
        if random_state is None:
            random_state = self._rng if self._rng is not None else np.random.RandomState(None)
        shape = self.mask.shape
        dx = ndimage.gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        dy = ndimage.gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha

        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices_x = (y + dy).reshape(-1)
        indices_y = (x + dx).reshape(-1)

        # image channels
        img = np.empty_like(self.image)
        for c in range(3):
            channel = ndimage.map_coordinates(self.image[..., c], [indices_x, indices_y], order=1, mode='reflect')
            img[..., c] = channel.reshape(shape)
        # mask with nearest
        mask_deformed = ndimage.map_coordinates(self.mask, [indices_x, indices_y], order=0, mode='reflect').reshape(shape)
        return img, mask_deformed

    def augment_once(self, do_flip=True, do_rotate=True, do_crop=True, do_color=True, do_noise=True, do_elastic=True, crop_size=None):
        img = self.image.copy()
        m = self.mask.copy()
        # flipping
        rand = self._rng
        if do_flip and ((rand.rand() < 0.5) if rand is not None else (random.random() < 0.5)):
            if (rand.rand() < 0.5) if rand is not None else (random.random() < 0.5):
                img = np.fliplr(img); m = np.fliplr(m)
            else:
                img = np.flipud(img); m = np.flipud(m)
        # rotation
        if do_rotate and ((rand.rand() < 0.5) if rand is not None else (random.random() < 0.5)):
            angle = rand.uniform(-30, 30) if rand is not None else random.uniform(-30, 30)
            img = np.array(Image.fromarray(img).rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0)))
            m = np.array(Image.fromarray(m).rotate(angle, resample=Image.NEAREST, fillcolor=0))
        # elastic
        if do_elastic and ((rand.rand() < 0.3) if rand is not None else (random.random() < 0.3)):
            temp = SegmentationAugmenter(img, m, rng=rand)
            a = rand.uniform(8, 30) if rand is not None else random.uniform(8, 30)
            s = rand.uniform(1, 4) if rand is not None else random.uniform(1, 4)
            img, m = temp.elastic_deformation(alpha=a, sigma=s, random_state=rand)
        # crop
        if do_crop and crop_size is not None and ((rand.rand() < 0.5) if rand is not None else (random.random() < 0.5)):
            temp = SegmentationAugmenter(img, m, rng=rand)
            img, m = temp.random_crop(crop_size)
        # color
        if do_color and ((rand.rand() < 0.7) if rand is not None else (random.random() < 0.7)):
            pil = Image.fromarray(img)
            b = rand.uniform(max(0, 1 - 0.2), 1 + 0.2) if rand is not None else random.uniform(max(0, 1 - 0.2), 1 + 0.2)
            c = rand.uniform(max(0, 1 - 0.2), 1 + 0.2) if rand is not None else random.uniform(max(0, 1 - 0.2), 1 + 0.2)
            s = rand.uniform(max(0, 1 - 0.2), 1 + 0.2) if rand is not None else random.uniform(max(0, 1 - 0.2), 1 + 0.2)
            pil = ImageEnhance.Brightness(pil).enhance(b)
            pil = ImageEnhance.Contrast(pil).enhance(c)
            pil = ImageEnhance.Color(pil).enhance(s)
            img = np.array(pil)
        # noise
        if do_noise and ((rand.rand() < 0.3) if rand is not None else (random.random() < 0.3)):
            if rand is not None:
                img = np.clip(img.astype(np.float32) + rand.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
            else:
                img = np.clip(img.astype(np.float32) + np.random.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
        return img, m

    def augment_batch(self, n_augmentations=5, crop_size=None):
        out = []
        for i in range(n_augmentations):
            out.append(self.augment_once(crop_size=crop_size))
        return out

    def visualize_augmentations(self, augmented_list=None, figsize=(12, 8), save_path=None):
        """Create a grid showing original + all augmentations. Display image and corresponding mask side by side."""
        if augmented_list is None:
            augmented_list = []
        total = 1 + len(augmented_list)
        cols = 2
        rows = total
        plt.figure(figsize=figsize)
        # original
        plt.subplot(rows, cols, 1)
        plt.imshow(self.image)
        plt.title('Original Image')
        plt.axis('off')
        plt.subplot(rows, cols, 2)
        plt.imshow(self.mask, cmap='tab20')
        plt.title('Original Mask')
        plt.axis('off')
        for i, (img, mask) in enumerate(augmented_list, start=1):
            plt.subplot(rows, cols, 2 * i + 1)
            plt.imshow(img)
            plt.title(f'Aug {i} Image')
            plt.axis('off')
            plt.subplot(rows, cols, 2 * i + 2)
            plt.imshow(mask, cmap='tab20')
            plt.title(f'Aug {i} Mask')
            plt.axis('off')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        plt.show()


# Utility functions

def class_distribution(mask):
    """Return dict {class_id: count}"""
    vals, counts = np.unique(mask, return_counts=True)
    return dict(zip(vals.tolist(), counts.tolist()))


def assert_mask_alignment(img, mask):
    """Quick visual overlay check: return overlay image where mask edges are shown in red over image.
    If mask and image sizes differ, resize mask to image size using nearest-neighbor to ensure alignment.
    """
    from skimage import segmentation
    # ensure mask is 2D (if palette PNG has channels, take first channel)
    if mask.ndim == 3:
        mask = mask[..., 0]
    # if size mismatch, resize mask to image size using nearest neighbor
    if mask.shape[0] != img.shape[0] or mask.shape[1] != img.shape[1]:
        pil_mask = Image.fromarray(mask)
        pil_mask = pil_mask.resize((img.shape[1], img.shape[0]), resample=Image.NEAREST)
        mask = np.array(pil_mask)
    edges = segmentation.find_boundaries(mask, mode='outer')
    overlay = img.copy()
    overlay[edges, 0] = 255
    overlay[edges, 1] = 0
    overlay[edges, 2] = 0
    return overlay
