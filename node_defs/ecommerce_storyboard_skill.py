from ..shared import *


class StoryboardList:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "LLM分镜文本": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "LLM输出的分镜文本，支持格式：\n1. 镜头1内容：描述\n1、镜头2内容：描述\n1：镜头3内容：描述"
                }),
                "选择索引": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("场景文本", "场景总数")
    FUNCTION = "select"
    CATEGORY = "API市场 / RunningHub"

    @classmethod
    def _parse(cls, text):
        items = []
        for line in (text or "").split("\n"):
            line = line.strip()
            if not line:
                continue
            content = re.sub(r"^\d{1,4}\s*[\.、：:\)]\s*", "", line)
            content = re.sub(r"镜头\d{0,4}内容[：:]?\s*", "", content)
            content = content.strip().lstrip("：:").strip()
            if content:
                items.append(content)
        return items

    def select(self, LLM分镜文本, 选择索引):
        items = self._parse(LLM分镜文本)
        total = len(items)
        idx = 选择索引 + 1
        if idx < 1 or idx > total:
            return ("", total)
        return (items[idx - 1], total)
