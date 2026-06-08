from ..shared import *
import re


class StringListMerge:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "合并模式": (["换行合并", "排序合并"], {"default": "换行合并"}),
            },
            "optional": {},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("合并字符串",)
    FUNCTION = "merge"
    CATEGORY = "API市场 / RunningHub"

    def merge(self, 合并模式, **kwargs):
        items = []

        str_items = [(k, v) for k, v in kwargs.items() if k.startswith("字符串") and v]
        str_items.sort(key=lambda x: int(re.search(r'(\d+)', x[0]).group(1)) if re.search(r'(\d+)', x[0]) else 0)

        for _, val in str_items:
            if val:
                items.append(val)

        if 合并模式 == "换行合并":
            return ("\n".join(items),)
        return ("".join(items),)
