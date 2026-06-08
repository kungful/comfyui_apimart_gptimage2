from ..shared import *


class ImageCount:
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("数量",)
    FUNCTION = "count_images"
    CATEGORY = "API市场 / RunningHub"

    def count_images(self, 图片):
        total = 0
        for img in 图片:
            if hasattr(img, 'shape') and img.dim() == 4:
                total += img.shape[0]
            else:
                total += 1
        return (total,)
