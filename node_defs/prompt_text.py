from ..shared import *


class PromptText:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "提示词": ("STRING", {
                    "multiline": True, "default": "",
                    "placeholder": "在此输入提示词..."
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("提示词",)
    FUNCTION = "get_prompt"
    CATEGORY = "API市场 / RunningHub"

    def get_prompt(self, 提示词):
        return (提示词,)
