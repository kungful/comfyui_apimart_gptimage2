WEB_DIRECTORY = "./js"

from .nodes import (UnifiedImageGenerator, PromptText, ImageCount, RunningHubLLMChat,
                    RunningHubLLMVisionChat, ImageRoleLabels, ReferenceImagePreprocessor,
                    FaceObfuscator, StoryboardSplitter, StoryboardList, StringListMerge)

NODE_CLASS_MAPPINGS = {
    "UnifiedImageGenerator": UnifiedImageGenerator,
    "PromptText": PromptText,
    "ImageCount": ImageCount,
    "RunningHubLLMChat": RunningHubLLMChat,
    "RunningHubLLMVisionChat": RunningHubLLMVisionChat,
    "ImageRoleLabels": ImageRoleLabels,
    "ReferenceImagePreprocessor": ReferenceImagePreprocessor,
    "FaceObfuscator": FaceObfuscator,
    "StoryboardSplitter": StoryboardSplitter,
    "StoryboardList": StoryboardList,
    "StringListMerge": StringListMerge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UnifiedImageGenerator": "统一图片生成器 (APIMart + RunningHub + Grsai)",
    "PromptText": "提示词输入",
    "ImageCount": "图片计数",
    "RunningHubLLMChat": "RunningHub LLM 对话",
    "RunningHubLLMVisionChat": "RunningHub LLM 视觉对话",
    "ImageRoleLabels": "参考图绑定提示词",
    "ReferenceImagePreprocessor": "参考图角色预处理",
    "FaceObfuscator": "人脸模糊处理器",
    "StoryboardSplitter": "分镜分割器",
    "StoryboardList": "分镜列表",
    "StringListMerge": "字符串列表合并",
}
