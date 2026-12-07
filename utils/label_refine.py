import numpy as np
from skimage.color import rgb2gray, rgb2hsv
from skimage.filters.rank import entropy
from skimage.filters import threshold_otsu
from skimage.morphology import disk
from skimage.util import img_as_ubyte


def refine_label(image, label, radius=7,
                 sigma_s=0.1, sigma_t=0.2,
                 threshold=0.1, min_tree_pixels=20):
    """
    Refine coarse land-cover labels using spectral and textural
    characteristics derived from VHR imagery.

    Parameters
    ----------
    image : ndarray (3, H, W)
        RGB imagery with pixel values ranging from 0 to 255.
    label : ndarray (H, W)
        Coarse-resolution ESA WorldCover labels resampled
        to the spatial dimensions of the VHR imagery.

    Returns
    -------
    refined_label : ndarray (H, W)
        Refined training labels:
        0 - Background
        1 - Tree canopy
        2 - Uncertain pixels
    """

    image = image.astype(np.float32) / 255.0
    label = np.squeeze(label)

    # Initialize binary labels from ESA WorldCover
    label = np.isin(label, [10, 95]).astype(np.uint8)

    # Extract spectral and textural features
    hsv = rgb2hsv(image, channel_axis=0).transpose(1, 2, 0)
    gray = rgb2gray(image, channel_axis=0)
    texture = entropy(img_as_ubyte(gray), disk(radius))

    refined_label = label.copy()
    tree_mask = label == 1
    background_mask = label == 0

    if tree_mask.sum() > min_tree_pixels:

        # Estimate local tree spectral and textural prototypes
        spectral_proto = hsv[tree_mask].mean(axis=0)
        texture_proto = texture[tree_mask].mean()

        # Gaussian spectral similarity
        spectral_dist = np.sum((hsv - spectral_proto) ** 2, axis=-1)
        spectral_sim = np.exp(-spectral_dist / (2 * sigma_s ** 2))

        # Gaussian textural similarity
        texture_dist = (texture - texture_proto) ** 2
        texture_sim = np.exp(-texture_dist / (2 * sigma_t ** 2))

        # Identify potentially mislabeled tree pixels
        uncertain_tree = tree_mask & (
            (spectral_sim < threshold) |
            (texture_sim < threshold)
        )

        # Identify potentially omitted tree pixels
        uncertain_background = background_mask & (
            (spectral_sim > threshold) &
            (texture_sim > threshold)
        )
        # 这里把uncertain pixels设置为2（不参与后续loss计算），也可以设置为255或者其他值。
        refined_label[uncertain_tree | uncertain_background] = 2 

    else:

        # Texture-based uncertainty estimation when tree labels
        # are insufficient for reliable prototype construction
        texture_threshold = threshold_otsu(texture)

        refined_label[
            background_mask & (texture > texture_threshold)
        ] = 2

    return refined_label
