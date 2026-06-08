import time
import json
import base64
import os
import io
import random
import logging
import re
from typing import Optional, List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

_cv2_available = None

SECRETS_FILE = os.path.join(os.path.dirname(__file__), "secrets.json")

def _load_secrets() -> dict:
    if os.path.exists(SECRETS_FILE):
        try:
            with open(SECRETS_FILE, "r") as f:
                return json.load(f)
        except:
            pass
    return {}

def _get_secret(key: str) -> str:
    secrets = _load_secrets()
    return secrets.get(key, "")

PROVIDER_OPTIONS = [
    "Grsai GPT-Image-2 [参考图≤16]",
    "Grsai GPT-Image-2-VIP [参考图≤16]",
    "Grsai Nano-Banana-Pro [参考图≤10]",
    "Grsai Nano-Banana-2 [参考图≤10]",
    "Grsai Nano-Banana-Fast [参考图≤10]",
    "GPT-Image-2 (官方渠道) [参考图≤16]",
    "GPT-Image-2 (非官方渠道) [参考图≤16]",
    "Gemini-3.1-Flash (非官方) [参考图≤14]",
    "Gemini-3.1-Flash (官方) [参考图≤14]",
    "Gemini-3-Pro (非官方) [参考图≤14]",
    "Gemini-3-Pro (官方) [参考图≤14]",
    "Gemini-2.5-Flash (非官方) [参考图≤14]",
    "Gemini-2.5-Flash (官方) [参考图≤14]",
    "Imagen-4.0 [不支持参考图]",
    "Grok-Imagine (文生图) [不支持参考图]",
    "Grok-Imagine (图生图) [参考图≤10]",
    "全能图片PRO-文生图-低价渠道版",
    "全能图片PRO-图生图-低价渠道版 [参考图≤10]",
    "全能图片PRO-文生图-官方稳定版",
    "全能图片PRO-图生图-官方稳定版 [参考图≤10]",
    "全能图片PRO-文生图Ultra-官方稳定版",
    "全能图片PRO-图生图Ultra-官方稳定版 [参考图≤10]",
    "全能图片V2-文生图-低价渠道版",
    "全能图片V2-图生图-低价渠道版 [参考图≤10]",
    "全能图片V2-文生图-官方稳定版",
    "全能图片V2-图生图-官方稳定版 [参考图≤14]",
]

SIZE_OPTIONS = [
    "1:1", "3:2", "2:3", "4:3", "3:4", "5:4", "4:5",
    "16:9", "9:16", "2:1", "1:2", "3:1", "1:3", "21:9", "9:21",
    "1:4", "4:1", "1:8", "8:1", "自动"
]
RESOLUTION_OPTIONS = ["1k", "2k", "4k", "0.5K", "1K", "2K", "4K", "8k"]
QUALITY_OPTIONS = ["自动", "低", "中", "高"]
OUTPUT_FORMAT_OPTIONS = ["png", "jpeg", "webp"]
BACKGROUND_OPTIONS = ["自动", "不透明", "透明"]
MODERATION_OPTIONS = ["自动", "低"]
MODERATION_MAP = {"自动": "auto", "低": "low"}
QUALITY_MAP = {"自动": "auto", "低": "low", "中": "medium", "高": "high"}
BACKGROUND_MAP = {"自动": "auto", "不透明": "opaque", "透明": "transparent"}
SIZE_MAP = {"自动": "auto"}
REFERENCE_IMAGE_MAX = 16

APIMART_BASE = "https://api.apimart.ai"
APIMART_GENERATE = f"{APIMART_BASE}/v1/images/generations"
APIMART_EDIT = f"{APIMART_BASE}/v1/images/edits"
APIMART_TASK = f"{APIMART_BASE}/v1/tasks/{{task_id}}"
APIMART_BATCH = f"{APIMART_BASE}/v1/tasks/batch"

RUNNINGHUB_BASE = "https://www.runninghub.ai"
RH_QUERY = f"{RUNNINGHUB_BASE}/openapi/v2/query"
RH_UPLOAD = "https://www.runninghub.cn/openapi/v2/media/upload/binary"

APIMART_BALANCE = f"{APIMART_BASE}/v1/balance"
RH_ACCOUNT = "https://www.runninghub.cn/uc/openapi/accountStatus"

RH_VALID_RATIOS = {"1:1", "3:2", "2:3", "4:3", "3:4", "5:4", "4:5", "16:9", "9:16", "21:9"}
RH_VALID_RATIOS_G31 = {"1:1", "3:2", "2:3", "4:3", "3:4", "5:4", "4:5",
                       "16:9", "9:16", "21:9", "1:4", "4:1", "1:8", "8:1"}

SIZE_RESOLUTION_PIXELS: Dict[str, Dict[str, str]] = {
    "1:1":  {"1k": "1024x1024", "2k": "2048x2048", "4k": "2880x2880"},
    "3:2":  {"1k": "1536x1024", "2k": "2048x1360", "4k": "3520x2336"},
    "2:3":  {"1k": "1024x1536", "2k": "1360x2048", "4k": "2336x3520"},
    "4:3":  {"1k": "1024x768",  "2k": "2048x1536", "4k": "3312x2480"},
    "3:4":  {"1k": "768x1024",  "2k": "1536x2048", "4k": "2480x3312"},
    "5:4":  {"1k": "1280x1024", "2k": "2560x2048", "4k": "3216x2576"},
    "4:5":  {"1k": "1024x1280", "2k": "2048x2560", "4k": "2576x3216"},
    "16:9": {"1k": "1536x864",  "2k": "2048x1152", "4k": "3840x2160"},
    "9:16": {"1k": "864x1536",  "2k": "1152x2048", "4k": "2160x3840"},
    "2:1":  {"1k": "2048x1024", "2k": "2688x1344", "4k": "3840x1920"},
    "1:2":  {"1k": "1024x2048", "2k": "1344x2688", "4k": "1920x3840"},
    "3:1":  {"1k": "1881x836",  "2k": "3072x1024", "4k": "3840x1280"},
    "1:3":  {"1k": "887x1774",  "2k": "1024x3072", "4k": "1280x3840"},
    "21:9": {"1k": "2016x864",  "2k": "2688x1152", "4k": "3840x1648"},
    "9:21": {"1k": "864x2016",  "2k": "1152x2688", "4k": "1648x3840"},
}

UNOFFICIAL_PRICES: Dict[str, float] = {"1k": 0.006, "2k": 0.012, "4k": 0.018}
RH_PRICES: Dict[str, float] = {"1k": 0.06, "2k": 0.06, "4k": 0.08}
RH_G31_PRICES: Dict[str, float] = {"1k": 0.03, "2k": 0.03, "4k": 0.04}
RH_OFFICIAL_PRICES: Dict[str, float] = {"1k": 0.12, "2k": 0.15, "4k": 0.20}
RH_OFFICIAL_G31_PRICES: Dict[str, float] = {"1k": 0.07, "2k": 0.11, "4k": 0.14}
RH_ULTRA_PRICES: Dict[str, float] = {"4k": 0.14, "8k": 0.16}
GEMINI31_PRICES: Dict[str, float] = {"0.5K": 0.03, "1K": 0.03, "2K": 0.04, "4K": 0.06}
GEMINI31_OFFICIAL_PRICES: Dict[str, float] = {"0.5K": 0.0536, "1K": 0.0536, "2K": 0.0808, "4K": 0.1208}
GEMINI3P_PRICES: Dict[str, float] = {"1K": 0.04, "2K": 0.06, "4K": 0.08}
GEMINI3P_OFFICIAL_PRICES: Dict[str, float] = {"1K": 0.1072, "2K": 0.15, "4K": 0.20}
GEMINI25_PRICES: float = 0.0125
GEMINI25_OFFICIAL_PRICES: float = 0.0312
IMAGEN4_PRICE: float = 0.04
GROK_PRICE: float = 0.04
GROK_VALID_SIZES = {"1:1", "16:9", "9:16", "3:2", "2:3"}

OFFICIAL_PRICE_TABLE: Dict[str, Dict[str, float]] = {
    "1024x1024": {"low": 0.00488, "medium": 0.04232, "high": 0.16872},
    "1536x1024": {"low": 0.00392, "medium": 0.03304, "high": 0.13184},
    "1024x1536": {"low": 0.00392, "medium": 0.03304, "high": 0.13184},
    "1024x768":  {"low": 0.00336, "medium": 0.02904, "high": 0.11568},
    "768x1024":  {"low": 0.00336, "medium": 0.02904, "high": 0.11568},
    "1280x1024": {"low": 0.00432, "medium": 0.03640, "high": 0.14696},
    "1024x1280": {"low": 0.00432, "medium": 0.03640, "high": 0.14696},
    "1536x864":  {"low": 0.00304, "medium": 0.02600, "high": 0.10360},
    "864x1536":  {"low": 0.00304, "medium": 0.02600, "high": 0.10360},
    "2048x1024": {"low": 0.00328, "medium": 0.02848, "high": 0.11344},
    "1024x2048": {"low": 0.00328, "medium": 0.02848, "high": 0.11344},
    "1881x836":  {"low": 0.00144, "medium": 0.01296, "high": 0.05144},
    "887x1774":  {"low": 0.00144, "medium": 0.01296, "high": 0.05144},
    "2016x864":  {"low": 0.00264, "medium": 0.02280, "high": 0.08848},
    "864x2016":  {"low": 0.00264, "medium": 0.02280, "high": 0.08848},
    "2048x2048": {"low": 0.00968, "medium": 0.08576, "high": 0.34264},
    "2048x1360": {"low": 0.00520, "medium": 0.04424, "high": 0.17656},
    "1360x2048": {"low": 0.00520, "medium": 0.04424, "high": 0.17656},
    "2048x1536": {"low": 0.00608, "medium": 0.05352, "high": 0.21352},
    "1536x2048": {"low": 0.00608, "medium": 0.05352, "high": 0.21352},
    "2560x2048": {"low": 0.00920, "medium": 0.07944, "high": 0.32136},
    "2048x2560": {"low": 0.00920, "medium": 0.07944, "high": 0.32136},
    "2048x1152": {"low": 0.00392, "medium": 0.03408, "high": 0.13576},
    "1152x2048": {"low": 0.00392, "medium": 0.03408, "high": 0.13576},
    "2688x1344": {"low": 0.00448, "medium": 0.03896, "high": 0.15536},
    "1344x2688": {"low": 0.00448, "medium": 0.03896, "high": 0.15536},
    "3072x1024": {"low": 0.00256, "medium": 0.02384, "high": 0.09496},
    "1024x3072": {"low": 0.00256, "medium": 0.02384, "high": 0.09496},
    "2688x1152": {"low": 0.00360, "medium": 0.03096, "high": 0.12056},
    "1152x2688": {"low": 0.00360, "medium": 0.03096, "high": 0.12056},
    "2880x2880": {"low": 0.01592, "medium": 0.14240, "high": 0.56936},
    "3520x2336": {"low": 0.01088, "medium": 0.09432, "high": 0.37696},
    "2336x3520": {"low": 0.01088, "medium": 0.09432, "high": 0.37696},
    "3312x2480": {"low": 0.01192, "medium": 0.10600, "high": 0.42368},
    "2480x3312": {"low": 0.01192, "medium": 0.10600, "high": 0.42368},
    "3216x2576": {"low": 0.01296, "medium": 0.11264, "high": 0.45624},
    "2576x3216": {"low": 0.01296, "medium": 0.11264, "high": 0.45624},
    "3840x2160": {"low": 0.00904, "medium": 0.08024, "high": 0.32032},
    "2160x3840": {"low": 0.00904, "medium": 0.08024, "high": 0.32032},
    "3840x1920": {"low": 0.00736, "medium": 0.06496, "high": 0.25928},
    "1920x3840": {"low": 0.00736, "medium": 0.06496, "high": 0.25928},
    "3840x1280": {"low": 0.00344, "medium": 0.03200, "high": 0.12760},
    "1280x3840": {"low": 0.00344, "medium": 0.03200, "high": 0.12760},
    "3840x1648": {"low": 0.00576, "medium": 0.05048, "high": 0.19688},
    "1648x3840": {"low": 0.00576, "medium": 0.05048, "high": 0.19688},
    "1536x512":  {"low": 0.00144, "medium": 0.01296, "high": 0.05144},
    "512x1536":  {"low": 0.00144, "medium": 0.01296, "high": 0.05144},
}

APIMART_MODEL_MAP = {
    "GPT-Image-2 (官方渠道) [参考图≤16]": "gpt-image-2-official",
    "GPT-Image-2 (非官方渠道) [参考图≤16]": "gpt-image-2",
    "Gemini-3.1-Flash (非官方) [参考图≤14]": "gemini-3.1-flash-image-preview",
    "Gemini-3.1-Flash (官方) [参考图≤14]": "gemini-3.1-flash-image-preview-official",
    "Gemini-3-Pro (非官方) [参考图≤14]": "gemini-3-pro-image-preview",
    "Gemini-3-Pro (官方) [参考图≤14]": "gemini-3-pro-image-preview-official",
    "Gemini-2.5-Flash (非官方) [参考图≤14]": "gemini-2.5-flash-image-preview",
    "Gemini-2.5-Flash (官方) [参考图≤14]": "gemini-2.5-flash-image-preview-official",
    "Imagen-4.0 [不支持参考图]": "imagen-4.0-apimart",
    "Grok-Imagine (文生图) [不支持参考图]": "grok-imagine-1.0-apimart",
    "Grok-Imagine (图生图) [参考图≤10]": "grok-imagine-1.0-edit-apimart",
}

RUNNINGHUB_LLM_BASE = "https://llm.runninghub.ai/v1"
RUNNINGHUB_LLM_MODELS = [
    "deepseek/deepseek-v4-pro",
    "qwen/qwen3.7-max",
    "bytedance/doubao-seed-2.0-pro",
    "minimax/minimax-m2.7",
]
RUNNINGHUB_LLM_VISION_MODELS = [
    "google/gemini-3.5-flash",
    "anthropic/claude-opus-4.8",
    "glm-5v-turbo",
    "xai/grok-4.3",
    "qwen/qwen3.6-plus",
    "bytedance/doubao-seed-2.0-pro",
    "bytedance/doubao-seed-2.0-code",
    "bytedance/doubao-seed-2.0-lite",
    "bytedance/doubao-seed-2.0-mini",
]
RUNNINGHUB_LLM_PRICES = {
    "deepseek/deepseek-v4-pro":     {"input": 0.013248,  "output": 0.026352},
    "qwen/qwen3.7-max":             {"input": 0.018,     "output": 0.054},
    "bytedance/doubao-seed-2.0-pro": {"input": 0.0032,   "output": 0.016},
    "minimax/minimax-m2.7":         {"input": 0.00216,   "output": 0.00864},
}
REASONING_EFFORT_OPTIONS = ["none", "minimal", "low", "medium", "high"]

REFERENCE_ROLE_OPTIONS = [
    "跳过/未使用",
    "服装/产品",
    "面部/角色",
    "姿势/动作",
    "背景/场景",
    "构图/镜头",
    "风格/质感",
    "颜色/材质",
    "文字/Logo",
    "主体身份/角色整体",
    "自定义",
]
REFERENCE_PRIORITY_OPTIONS = ["自动", "最高", "高", "中", "低"]
REFERENCE_CONFLICT_OPTIONS = ["严格绑定", "平衡融合", "创意参考"]
REFERENCE_FACE_IGNORE_ROLES = {
    "服装/产品", "姿势/动作", "背景/场景", "构图/镜头", "风格/质感", "颜色/材质", "文字/Logo"
}
DEFAULT_REFERENCE_CUSTOM_RULES = """服装/产品参考图：只提取服装或产品的款式、颜色、材质、纹理、图案、Logo和结构，不参考人物身份、脸、发型、肤色、姿势、背景和构图。
面部/角色参考图：只提取人物身份、脸型、五官、发型和可辨识身份特征，不参考服装、姿势、背景、灯光和构图。
姿势/动作参考图：只提取身体姿态、肢体角度、动作方向和人体构型，不参考脸、发型、服装颜色、服装款式、背景和人物身份。
背景/场景参考图：只提取场景空间、背景元素、灯光氛围、色温和空间层次，不参考人物身份、服装、姿势和主体产品形状。
构图/镜头参考图：只提取镜头角度、景别、主体位置、透视关系和画面留白，不参考人物身份、服装、材质和背景具体物件。
风格/质感参考图：只提取画面风格、质感、渲染方式、光影风格和后期效果，不参考具体人物、具体服装、具体产品结构和构图位置。
颜色/材质参考图：只提取配色、色彩比例、材质观感、表面反射、粗糙度和纹理方向，不参考人物身份、姿势、背景和构图。
文字/Logo参考图：只提取文字内容、Logo形状、品牌标识、排版位置和图形边界，不参考人物身份、服装整体款式、背景和姿势。
冲突处理：如果不同参考图的信息冲突，优先使用优先级更高的参考图；面部身份不得从服装图、姿势图、背景图、风格图中继承。
最终检查：不要平均、混合或交换不同参考图的身份、服装、姿势、背景和风格来源。"""
REFERENCE_ROLE_PROFILES = {
    "服装/产品": {
        "code": "CLOTHING_PRODUCT",
        "priority": "高",
        "use": "服装/产品的款式、剪裁、轮廓、颜色、材质、纹理、图案、结构和工艺细节",
        "avoid": "人物身份、脸、五官、发型、肤色、身体比例、姿势、背景、灯光和构图",
    },
    "面部/角色": {
        "code": "FACE_IDENTITY",
        "priority": "最高",
        "use": "脸型、五官、面部比例、角色身份、发型和可见的独特身份特征",
        "avoid": "服装款式、身体姿势、背景、灯光、构图、产品材质",
    },
    "姿势/动作": {
        "code": "POSE_ACTION",
        "priority": "高",
        "use": "身体姿态、动作方向、肢体角度、站坐姿、动态趋势和人体构型",
        "avoid": "脸、五官、人物身份、发型、肤色、服装款式、颜色、材质、背景",
    },
    "背景/场景": {
        "code": "BACKGROUND_SCENE",
        "priority": "中",
        "use": "环境、背景空间、场景元素、灯光氛围、色温和空间层次",
        "avoid": "人物身份、脸、服装细节、主体产品形状、动作姿态",
    },
    "构图/镜头": {
        "code": "COMPOSITION_CAMERA",
        "priority": "中",
        "use": "画面构图、镜头角度、景别、主体位置、透视关系和留白比例",
        "avoid": "人物身份、脸、服装细节、产品材质、背景具体物件",
    },
    "风格/质感": {
        "code": "STYLE_TEXTURE",
        "priority": "低",
        "use": "整体风格、质感、渲染方式、光影风格、画面气质和后期效果",
        "avoid": "具体人物身份、具体服装款式、具体产品结构、构图位置",
    },
    "颜色/材质": {
        "code": "COLOR_MATERIAL",
        "priority": "中",
        "use": "配色、色彩比例、材质观感、表面反射、粗糙度和纹理方向",
        "avoid": "人物身份、脸、姿势、背景、构图、非材质类造型",
    },
    "文字/Logo": {
        "code": "TEXT_LOGO",
        "priority": "高",
        "use": "文字内容、Logo形状、品牌标识、排版位置和图形边界",
        "avoid": "人物身份、脸、服装整体款式、背景和姿势",
    },
    "主体身份/角色整体": {
        "code": "CHARACTER_IDENTITY",
        "priority": "最高",
        "use": "角色整体身份、脸、发型、体态、标志性配饰和可辨识身份特征",
        "avoid": "背景、镜头构图、无关服装变化、非身份相关材质",
    },
}

RH_ENDPOINTS = {
    "全能图片PRO-文生图-低价渠道版": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-pro/text-to-image",
    "全能图片PRO-图生图-低价渠道版 [参考图≤10]": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-pro/edit",
    "全能图片V2-文生图-低价渠道版": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-g31-flash/text-to-image",
    "全能图片V2-图生图-低价渠道版 [参考图≤10]": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-g31-flash/image-to-image",
    "全能图片V2-文生图-官方稳定版": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-g31-flash-official/text-to-image",
    "全能图片V2-图生图-官方稳定版 [参考图≤14]": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-g31-flash-official/image-to-image",
    "全能图片PRO-文生图-官方稳定版": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-pro-official/text-to-image",
    "全能图片PRO-图生图-官方稳定版 [参考图≤10]": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-pro-official/edit",
    "全能图片PRO-文生图Ultra-官方稳定版": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-pro-official/text-to-image-ultra",
    "全能图片PRO-图生图Ultra-官方稳定版 [参考图≤10]": f"{RUNNINGHUB_BASE}/openapi/v2/rhart-image-n-pro-official/edit-ultra",
}

RH_IS_I2I = {
    "全能图片PRO-图生图-低价渠道版 [参考图≤10]", "全能图片V2-图生图-低价渠道版 [参考图≤10]",
    "全能图片V2-图生图-官方稳定版 [参考图≤14]", "全能图片PRO-图生图-官方稳定版 [参考图≤10]",
    "全能图片PRO-图生图Ultra-官方稳定版 [参考图≤10]",
}

RH_VALID_RATIOS_CONFIG = {
    p: RH_VALID_RATIOS_G31 for p in [
        "全能图片V2-文生图-低价渠道版", "全能图片V2-图生图-低价渠道版 [参考图≤10]",
        "全能图片V2-文生图-官方稳定版", "全能图片V2-图生图-官方稳定版 [参考图≤14]",
    ] + list(RH_VALID_RATIOS)
}

RH_MAX_REFS = {
    "全能图片V2-图生图-官方稳定版 [参考图≤14]": 14,
    "全能图片PRO-图生图Ultra-官方稳定版 [参考图≤10]": 14,
}

RH_RESOLUTIONS = {
    "全能图片PRO-文生图Ultra-官方稳定版": ["4k", "8k"],
    "全能图片PRO-图生图Ultra-官方稳定版 [参考图≤10]": ["4k", "8k"],
}

GRSAI_BASE = "https://grsai.dakka.com.cn"
GRSAI_GENERATE = f"{GRSAI_BASE}/v1/api/generate"
GRSAI_RESULT = f"{GRSAI_BASE}/v1/api/result"
GRSAI_BALANCE = f"{GRSAI_BASE}/client/openapi/getAPIKeyCredits"

GRSAI_MODEL_MAP = {
    "Grsai GPT-Image-2 [参考图≤16]": "gpt-image-2",
    "Grsai GPT-Image-2-VIP [参考图≤16]": "gpt-image-2-vip",
    "Grsai Nano-Banana-Pro [参考图≤10]": "nano-banana-pro",
    "Grsai Nano-Banana-2 [参考图≤10]": "nano-banana-2",
    "Grsai Nano-Banana-Fast [参考图≤10]": "nano-banana-fast",
}

GRSAI_MAX_REFS = {
    "Grsai Nano-Banana-Pro [参考图≤10]": 10,
    "Grsai Nano-Banana-2 [参考图≤10]": 10,
    "Grsai Nano-Banana-Fast [参考图≤10]": 10,
    "Grsai GPT-Image-2 [参考图≤16]": 16,
    "Grsai GPT-Image-2-VIP [参考图≤16]": 16,
}

GRSAI_NANO_VALID_RATIOS = {
    "1:1", "16:9", "9:16", "4:3", "3:4",
    "3:2", "2:3", "5:4", "4:5", "21:9",
}

GRSAI_NANO_EXTRA_RATIOS = {
    "1:4", "4:1", "1:8", "8:1",
}

GRSAI_IMAGE_SIZE_OPTIONS = {
    "nano-banana-2": {"1k": "1K", "2k": "2K", "4k": "4K"},
    "nano-banana-pro": {"1k": "1K", "2k": "2K", "4k": "4K"},
    "nano-banana-fast": {"1k": "1K"},
    "nano-banana": {"1k": "1K"},
}

GRSAI_NO_IMAGE_SIZE_MODELS = {
    "nano-banana-fast",
    "nano-banana",
}

GRSAI_IS_GRSAI = {
    k: True for k in GRSAI_MODEL_MAP
}

GRSAI_CREDIT_PRICING: Dict[str, Dict[str, float]] = {
    "gpt-image-2":     {"1k": 10, "2k": 20, "4k": 30},
    "gpt-image-2-vip": {"1k": 15, "2k": 30, "4k": 45},
    "nano-banana-pro": {"1k": 5,  "2k": 10, "4k": 15},
    "nano-banana-2":   {"1k": 3,  "2k": 6,  "4k": 9},
    "nano-banana-fast": {"1k": 1},
}


def _get_pixel_str(size: str, resolution: str) -> str:
    if size == "自动":
        size = "1:1"
    return SIZE_RESOLUTION_PIXELS.get(size, {}).get(resolution, "1024x1024")


def _estimate_cost(provider: str, size: str, resolution: str, quality: str, n: int) -> str:
    def _fmt_usd(v): return f"${v:.4f} USD"
    def _fmt_rmb(v): return f"¥{v:.2f} RMB"

    pixel_str = _get_pixel_str(size, resolution)

    if provider == "GPT-Image-2 (非官方渠道) [参考图≤16]":
        unit = UNOFFICIAL_PRICES.get(resolution, 0.006)
        return f"单价: {_fmt_usd(unit)} ({resolution} {pixel_str})"
    elif provider == "GPT-Image-2 (官方渠道) [参考图≤16]":
        q = QUALITY_MAP.get(quality, quality)
        q_for_price = "low" if q == "auto" else q
        total_w, total_h = pixel_str.split("x")
        if pixel_str in OFFICIAL_PRICE_TABLE and q_for_price in OFFICIAL_PRICE_TABLE[pixel_str]:
            unit = OFFICIAL_PRICE_TABLE[pixel_str][q_for_price]
        else:
            w, h = int(total_w), int(total_h)
            mp = (w * h) / 1_000_000
            if q_for_price == "low": unit = max(0.00144, round(mp * 0.004, 5))
            elif q_for_price == "medium": unit = max(0.01296, round(mp * 0.035, 5))
            else: unit = max(0.05144, round(mp * 0.14, 5))
        if n > 1:
            total = unit * n
            return f"单价: {_fmt_usd(unit)} ({q} {resolution} {pixel_str}) | 总价: {_fmt_usd(total)} ({_fmt_usd(unit)}x{n})"
        else:
            return f"单价: {_fmt_usd(unit)} ({q} {resolution} {pixel_str})"
    elif provider in ("Gemini-3.1-Flash (非官方) [参考图≤14]",):
        unit = GEMINI31_PRICES.get(resolution, 0.03)
        return f"单价: {_fmt_usd(unit)} ({resolution})" + (f" | 总价: {_fmt_usd(unit * n)}" if n > 1 else "")
    elif provider in ("Gemini-3.1-Flash (官方) [参考图≤14]",):
        unit = GEMINI31_OFFICIAL_PRICES.get(resolution, 0.0536)
        return f"单价: {_fmt_usd(unit)} ({resolution})" + (f" | 总价: {_fmt_usd(unit * n)}" if n > 1 else "")
    elif provider in ("Gemini-3-Pro (非官方) [参考图≤14]",):
        unit = GEMINI3P_PRICES.get(resolution, 0.04)
        return f"单价: {_fmt_usd(unit)} ({resolution})" + (f" | 总价: {_fmt_usd(unit * n)}" if n > 1 else "")
    elif provider in ("Gemini-3-Pro (官方) [参考图≤14]",):
        unit = GEMINI3P_OFFICIAL_PRICES.get(resolution, 0.1072)
        return f"单价: {_fmt_usd(unit)} ({resolution})" + (f" | 总价: {_fmt_usd(unit * n)}" if n > 1 else "")
    elif provider in ("Gemini-2.5-Flash (非官方) [参考图≤14]",):
        unit = GEMINI25_PRICES
        return f"单价: {_fmt_usd(unit)} (1K)" + (f" | 总价: {_fmt_usd(unit * n)}" if n > 1 else "")
    elif provider in ("Gemini-2.5-Flash (官方) [参考图≤14]",):
        unit = GEMINI25_OFFICIAL_PRICES
        return f"单价: {_fmt_usd(unit)} (1K)" + (f" | 总价: {_fmt_usd(unit * n)}" if n > 1 else "")
    elif provider == "Imagen-4.0 [不支持参考图]":
        return f"单价: {_fmt_usd(IMAGEN4_PRICE)}"
    elif provider == "Grok-Imagine (文生图) [不支持参考图]":
        return f"单价: {_fmt_usd(GROK_PRICE)}" + (f" | 总价: {_fmt_usd(GROK_PRICE * n)}" if n > 1 else "")
    elif provider == "Grok-Imagine (图生图) [参考图≤10]":
        return f"单价: {_fmt_usd(GROK_PRICE)}" + (f" | 总价: {_fmt_usd(GROK_PRICE * n)}" if n > 1 else "")
    elif provider in ("全能图片PRO-文生图-低价渠道版", "全能图片PRO-图生图-低价渠道版 [参考图≤10]"):
        return f"单价: {_fmt_rmb(RH_PRICES.get(resolution, 0.06))} ({resolution})"
    elif provider in ("全能图片V2-文生图-低价渠道版", "全能图片V2-图生图-低价渠道版 [参考图≤10]"):
        return f"单价: {_fmt_rmb(RH_G31_PRICES.get(resolution, 0.03))} ({resolution})"
    elif provider in ("全能图片PRO-文生图-官方稳定版", "全能图片PRO-图生图-官方稳定版 [参考图≤10]"):
        return f"单价: {_fmt_rmb(RH_OFFICIAL_PRICES.get(resolution, 0.12))} ({resolution})"
    elif provider in ("全能图片V2-文生图-官方稳定版", "全能图片V2-图生图-官方稳定版 [参考图≤14]"):
        return f"单价: {_fmt_rmb(RH_OFFICIAL_G31_PRICES.get(resolution, 0.07))} ({resolution})"
    elif "Ultra" in provider:
        return f"单价: {_fmt_rmb(RH_ULTRA_PRICES.get(resolution, 0.16))} ({resolution})"
    elif provider in ("Grsai GPT-Image-2 [参考图≤16]", "Grsai GPT-Image-2-VIP [参考图≤16]",
                      "Grsai Nano-Banana-Pro [参考图≤10]", "Grsai Nano-Banana-2 [参考图≤10]",
                      "Grsai Nano-Banana-Fast [参考图≤10]"):
        model_id = GRSAI_MODEL_MAP.get(provider, "")
        pricing = GRSAI_CREDIT_PRICING.get(model_id, {})
        unit = pricing.get(resolution, "?")
        return f"积分预估: {unit} 积分 ({resolution})" + (f" | 总: {unit * n}" if isinstance(unit, (int, float)) and n > 1 else f"")
    return "unknown"


def _get_api_key(provider: str) -> str:
    is_rh = provider.startswith("全能图片")
    is_grsai = provider.startswith("Grsai")
    if is_grsai:
        secret_name = "grsai"
    elif is_rh:
        secret_name = "runninghub"
    else:
        secret_name = "apimart"

    file_key = _get_secret(secret_name)
    if file_key:
        return file_key

    if is_grsai:
        env_var = "GRSAI_API_KEY"
    elif is_rh:
        env_var = "RUNNINGHUB_API_KEY"
    else:
        env_var = "APIMART_API_KEY"

    env_key = os.environ.get(env_var, "")
    if env_key:
        return env_key
    raise ValueError(f"请在插件目录 {SECRETS_FILE} 中配置密钥，或设置环境变量 {env_var}")


def _get_runninghub_llm_api_key() -> str:
    api_key = _get_secret("runninghub") or os.environ.get("RUNNINGHUB_API_KEY", "")
    if not api_key:
        raise ValueError(f"请在插件目录 {SECRETS_FILE} 中配置RunningHub密钥，或设置环境变量 RUNNINGHUB_API_KEY")
    return api_key


def _comfy_image_to_base64(image_tensor: torch.Tensor, fmt: str = "PNG", quality: int = 85) -> List[str]:
    results = []
    if image_tensor is None:
        return results
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    for i in range(image_tensor.shape[0]):
        img_np = (image_tensor[i].cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np, mode="RGB")
        buf = io.BytesIO()
        save_fmt = fmt or "PNG"
        save_kwargs = {"format": save_fmt}
        if save_fmt.upper() == "JPEG":
            save_kwargs["quality"] = quality
        pil_img.save(buf, **save_kwargs)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        mime = f"image/{save_fmt.lower()}"
        results.append(f"data:{mime};base64,{b64}")
    return results


def _mask_to_base64(mask_tensor: torch.Tensor) -> str:
    if mask_tensor.dim() == 3:
        mask_tensor = mask_tensor.squeeze(0)
    mask_np = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)
    pil_img = Image.fromarray(mask_np, mode="L")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _upload_image_to_rh(api_key: str, image_tensor: torch.Tensor) -> List[str]:
    urls = []
    b64_list = _comfy_image_to_base64(image_tensor)
    headers = {"Authorization": f"Bearer {api_key}"}
    for b64_data in b64_list:
        _, encoded = b64_data.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        try:
            resp = _request_with_proxy_fallback(requests.post, RH_UPLOAD, headers=headers,
                                 files={"file": ("image.png", img_bytes, "image/png")}, timeout=60)
            data = resp.json()
            if data.get("code") == 0:
                dl = data.get("data", {}).get("download_url", "")
                if dl: urls.append(dl)
            else:
                logger.warning(f"RH上传失败: {data}")
        except Exception as e:
            logger.error(f"RH上传错误: {e}")
    return urls


def _is_runninghub_domain(url: str) -> bool:
    """Check if URL belongs to RunningHub or Grsai (domains that prefer direct connection)."""
    return any(d in url for d in ["runninghub.cn", "runninghub.ai", "llm.runninghub.cn",
                                  "llm.runninghub.ai", "grsai.dakka.com.cn", "grsaiapi.com"])


_FORCE_PROXY_FOR_APIMART = False  # 全局控制开关，True时优先代理，False时优先直连

def _request_with_proxy_fallback(method, url, force_proxy=None, **kwargs):
    # 判断是否为RunningHub域名
    is_rh = _is_runninghub_domain(url)
    # 对于APImart，检查全局开关
    use_force_proxy = force_proxy if force_proxy is not None else _FORCE_PROXY_FOR_APIMART
    try_direct_first = is_rh or not use_force_proxy
    
    if try_direct_first:
        # 直连优先（默认情况：RunningHub或APImart非强制代理模式）
        for attempt in range(3):
            try:
                return method(url, **{**kwargs, "proxies": {"http": None, "https": None}})
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt < 2:
                    logger.warning(f"直连失败 ({attempt+1}/3): {e}，{0.5*(attempt+1):.1f}s后重试...")
                    time.sleep(0.5 * (attempt + 1))
                else:
                    logger.warning("直连连败3次，尝试代理...")
        for attempt in range(3):
            try:
                return method(url, **kwargs)
            except (requests.exceptions.ProxyError, requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout) as e:
                if attempt < 2:
                    logger.warning(f"代理请求失败 ({attempt+1}/3): {e}，{0.5*(attempt+1):.1f}s后重试...")
                    time.sleep(0.5 * (attempt + 1))
        raise requests.exceptions.ConnectionError(f"直连+代理共6次均失败: {url}")
    else:
        # 代理优先（APImart强制代理模式）
        for attempt in range(3):
            try:
                resp = method(url, **kwargs)
                return resp
            except (requests.exceptions.ProxyError, requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout) as e:
                if attempt < 2:
                    logger.warning(f"代理请求失败 ({attempt+1}/3): {e}，{0.5*(attempt+1):.1f}s后重试...")
                    time.sleep(0.5 * (attempt + 1))
                else:
                    logger.warning("代理连败3次，尝试直连...")
        for attempt in range(3):
            try:
                return method(url, **{**kwargs, "proxies": {"http": None, "https": None}})
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt < 2:
                    logger.warning(f"直连失败 ({attempt+1}/3): {e}，{0.5*(attempt+1):.1f}s后重试...")
                    time.sleep(0.5 * (attempt + 1))
        raise requests.exceptions.ConnectionError(f"代理+直连共6次均失败: {url}")


def _query_apimart_balance(api_key: str) -> Optional[Dict[str, Any]]:
    try:
        headers = {"Authorization": f"Bearer {api_key}"}
        resp = _request_with_proxy_fallback(requests.get, APIMART_BALANCE, headers=headers, timeout=15)
        data = resp.json()
        if data.get("success"):
            return data
        logger.warning(f"APIMart余额查询失败: {data.get('message', '未知错误')}")
    except Exception as e:
        logger.warning(f"APIMart余额查询异常: {e}")
    return None


def _query_runninghub_balance(api_key: str) -> Optional[Dict[str, Any]]:
    try:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        resp = _request_with_proxy_fallback(requests.post, RH_ACCOUNT, json={"apikey": api_key},
                                            headers=headers, timeout=15)
        data = resp.json()
        if data.get("code") == 0:
            return data.get("data", {})
        logger.warning(f"RunningHub余额查询失败: {data.get('msg', '未知错误')}")
    except Exception as e:
        logger.warning(f"RunningHub余额查询异常: {e}")
    return None


def _query_grsai_credits(api_key: str) -> Optional[Dict[str, Any]]:
    try:
        headers = {"Content-Type": "application/json"}
        resp = _request_with_proxy_fallback(
            requests.post, GRSAI_BALANCE,
            json={"apiKey": api_key}, headers=headers, timeout=15
        )
        data = resp.json()
        if data.get("code") == 0:
            return data.get("data", {})
        logger.warning(f"Grsai积分查询失败: {data.get('msg', '未知错误')}")
    except Exception as e:
        logger.warning(f"Grsai积分查询异常: {e}")
    return None


def _download_image(url: str, max_retries: int = 3) -> Optional[Image.Image]:
    for attempt in range(max_retries):
        try:
            resp = _request_with_proxy_fallback(requests.get, url, timeout=60)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception as e:
            logger.warning(f"下载 {attempt+1}/{max_retries} 失败: {e}")
            if attempt < max_retries - 1:
                time.sleep(0.5)
    return None


def _pil_to_comfy(pil_image: Image.Image) -> torch.Tensor:
    img_np = np.array(pil_image).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).unsqueeze(0)


def _ensure_cv2_available() -> bool:
    global _cv2_available
    if _cv2_available is None:
        try:
            import cv2  # noqa: F401
            _cv2_available = True
        except ImportError:
            _cv2_available = False
    return bool(_cv2_available)


def _obfuscate_faces_tensor(image_tensor: torch.Tensor, pixel_strength: int = 8,
                            detection_precision: float = 1.05, min_face_size: int = 20,
                            padding_ratio: float = 0.5):
    if image_tensor is None or not _ensure_cv2_available():
        return image_tensor, 0

    import cv2

    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')

    processed = []
    total_faces = 0
    pixel_strength = max(2, int(pixel_strength))
    for i in range(image_tensor.shape[0]):
        img_np = np.clip(image_tensor[i].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = list(face_cascade.detectMultiScale(
            img_gray, scaleFactor=detection_precision, minNeighbors=3,
            minSize=(min_face_size, min_face_size)
        )) + list(profile_cascade.detectMultiScale(
            img_gray, scaleFactor=detection_precision, minNeighbors=3,
            minSize=(min_face_size, min_face_size)
        ))
        total_faces += len(faces)

        for (x, y, w, h) in faces:
            pad = int(max(w, h) * padding_ratio)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(img_bgr.shape[1], x + w + pad), min(img_bgr.shape[0], y + h + pad)
            roi = img_bgr[y1:y2, x1:x2]
            if roi.size > 0:
                h_r, w_r = roi.shape[:2]
                tiny = cv2.resize(
                    roi,
                    (max(2, w_r // pixel_strength), max(2, h_r // pixel_strength)),
                    interpolation=cv2.INTER_LINEAR,
                )
                img_bgr[y1:y2, x1:x2] = cv2.resize(tiny, (w_r, h_r), interpolation=cv2.INTER_NEAREST)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        processed.append(torch.from_numpy(img_rgb.astype(np.float32) / 255.0).unsqueeze(0))

    return torch.cat(processed, dim=0), total_faces


def _infer_reference_role(label: str) -> str:
    label = (label or "").strip().lower()
    if not label:
        return "跳过/未使用"
    role_keywords = [
        ("服装/产品", ["服装", "款式", "颜色", "版型", "衣服", "产品", "实物", "面料",
                    "运动内衣", "外套", "裤子", "裙子", "上衣", "下装", "配饰", "材质",
                    "纹理", "印花", "图案", "3d", "精修", "结构", "product", "clothing"]),
        ("姿势/动作", ["动作", "姿势", "姿态", "pose", "动态", "肢体", "摆姿", "站姿", "坐姿", "造型"]),
        ("面部/角色", ["面部", "脸", "五官", "角色", "原型", "face", "肖像", "形象",
                    "人像", "人物特征", "长相", "容貌", "写实", "identity"]),
        ("背景/场景", ["背景", "场景", "环境", "ground", "棚拍", "布景", "灯光", "光线", "氛围"]),
        ("构图/镜头", ["结构", "构图", "布局", "frame", "排版", "镜头", "视角", "景别", "composition"]),
        ("风格/质感", ["风格", "质感", "渲染", "调性", "影调", "style", "texture"]),
        ("文字/Logo", ["文字", "logo", "标志", "品牌", "字体", "排版"]),
    ]
    for role, keywords in role_keywords:
        if any(kw in label for kw in keywords):
            return role
    return "自定义"


def _reference_profile(role: str, note: str = "") -> Dict[str, str]:
    if role in REFERENCE_ROLE_PROFILES:
        return REFERENCE_ROLE_PROFILES[role]
    custom_text = note.strip() if note else "用户自定义用途"
    return {
        "code": "CUSTOM_REFERENCE",
        "priority": "中",
        "use": custom_text,
        "avoid": "所有未明确要求继承的身份、服装、姿势、背景和风格特征",
    }


def _resolve_reference_priority(role: str, priority: str, note: str = "") -> str:
    if priority and priority != "自动":
        return priority
    return _reference_profile(role, note).get("priority", "中")


def _build_structured_reference_block(items: List[Dict[str, Any]],
                                      conflict_policy: str = "严格绑定",
                                      custom_rules: str = "") -> str:
    active = []
    for item in items:
        role = item.get("role") or "跳过/未使用"
        note = (item.get("note") or "").strip()
        legacy = (item.get("legacy_label") or "").strip()
        if role == "跳过/未使用":
            role = _infer_reference_role(legacy or note)
        if role == "跳过/未使用":
            continue
        slot = int(item.get("slot", len(active) + 1))
        order = len(active) + 1
        priority = _resolve_reference_priority(role, item.get("priority", "自动"), note or legacy)
        profile = _reference_profile(role, note or legacy)
        active.append({
            "order": order,
            "slot": slot,
            "role": role,
            "priority": priority,
            "code": profile["code"],
            "use": profile["use"],
            "avoid": profile["avoid"],
            "note": note or legacy,
        })

    if not active:
        return ""

    face_orders = [
        str(item["order"]) for item in active
        if item["role"] in ("面部/角色", "主体身份/角色整体")
    ]
    clothing_orders = [str(item["order"]) for item in active if item["role"] == "服装/产品"]
    pose_orders = [str(item["order"]) for item in active if item["role"] == "姿势/动作"]

    lines = []
    lines.append("=" * 60)
    lines.append("[REFERENCE IMAGE BINDING - DO NOT MIX SOURCES]")
    lines.append("=" * 60)
    lines.append("The reference images are received by the model in the exact order below.")
    lines.append("Follow each binding literally. Use only the allowed features from each image.")
    lines.append("")
    lines.append("GLOBAL CONFLICT POLICY:")
    if conflict_policy == "平衡融合":
        lines.append("- Balanced mode: preserve each bound feature, but allow gentle style blending when it does not conflict.")
    elif conflict_policy == "创意参考":
        lines.append("- Creative mode: use bindings as strong guidance, but allow mild creative variation outside locked features.")
    else:
        lines.append("- Strict mode: if references conflict, use the higher-priority binding and ignore the lower-priority feature.")
    lines.append("- Face/identity must never be copied from clothing, pose, background, style, color, text, or composition references.")
    lines.append("- Clothing/product must never be replaced by face, pose, background, style, or composition references.")
    lines.append("- Pose must never overwrite face identity or clothing/product identity.")
    lines.append("")
    lines.append("IMAGE MAP:")
    for item in active:
        if item["slot"] == item["order"]:
            lines.append(f"- Model image #{item['order']} = ComfyUI input 参考图{item['slot']} | ROLE={item['code']} | PRIORITY={item['priority']}")
        else:
            lines.append(f"- Model image #{item['order']} = ComfyUI input 参考图{item['slot']} | ROLE={item['code']} | PRIORITY={item['priority']} (slot index differs from model order)")
    lines.append("")
    lines.append("PER-IMAGE RULES:")
    for item in active:
        lines.append(f"Reference Image #{item['order']} / ComfyUI 参考图{item['slot']}")
        lines.append(f"ROLE: {item['code']} / {item['role']}")
        lines.append(f"PRIORITY: {item['priority']}")
        lines.append(f"USE ONLY: {item['use']}")
        lines.append(f"DO NOT USE: {item['avoid']}")
        if item["note"]:
            lines.append(f"USER NOTE: {item['note']}")
        lines.append("")

    if face_orders:
        lines.append(f"FACE LOCK: final face/identity comes only from model image #{'、'.join(face_orders)}.")
    if clothing_orders:
        lines.append(f"CLOTHING/PRODUCT LOCK: clothing/product details come only from model image #{'、'.join(clothing_orders)}.")
    if pose_orders:
        lines.append(f"POSE LOCK: body pose/action comes only from model image #{'、'.join(pose_orders)}.")

    if custom_rules and custom_rules.strip():
        lines.append("")
        lines.append("EXTRA USER RULES:")
        for rule in custom_rules.strip().split("\n"):
            rule = rule.strip()
            if rule:
                lines.append(f"- {rule}")

    lines.append("")
    lines.append("FINAL CHECK BEFORE GENERATION:")
    lines.append("- Do not average, merge, or swap identity/clothing/pose/background across reference images.")
    lines.append("- If a feature is not listed under USE ONLY for an image, ignore that feature from that image.")
    lines.append("=" * 60)
    lines.append("")
    return "\n".join(lines)


def _build_image_role_block(labels: List[str], num_images: int, custom_rules: str = "") -> str:
    """Backward-compatible wrapper for older workflows that only provide free-text labels."""
    items = []
    for i, label in enumerate(labels):
        idx = i + 1
        if idx > num_images:
            break
        label = (label or "").strip()
        if not label:
            continue
        items.append({
            "slot": idx,
            "role": _infer_reference_role(label),
            "priority": "自动",
            "note": label,
            "legacy_label": label,
        })
    return _build_structured_reference_block(items, "严格绑定", custom_rules)


def _label_to_instruction(label: str) -> str:
    role = _infer_reference_role(label)
    if role == "跳过/未使用":
        return ""
    profile = _reference_profile(role, label)
    return f"USE ONLY: {profile['use']}；DO NOT USE: {profile['avoid']}。"


def _optimize_prompt_via_llm(rh_api_key: str, raw_prompt: str,
                              llm_model: str) -> Optional[str]:
    """Use RunningHub LLM to rewrite the prompt."""
    try:
        system_msg = (
            "You are a professional AI image generation prompt engineer. "
            "Rewrite the user's prompt into an extremely detailed, structured English prompt. "
            "Preserve ALL reference image instructions and role descriptions exactly as specified. "
            "Output ONLY the prompt content, no extra explanations."
        )

        user_msg = raw_prompt

        headers = {"Authorization": f"Bearer {rh_api_key}", "Content-Type": "application/json"}
        payload = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": 4096,
            "temperature": 0.7,
            "top_p": 1,
            "reasoning_effort": "none",
        }

        url = f"{RUNNINGHUB_LLM_BASE}/chat/completions"
        resp = requests.post(
            url, json=payload, headers=headers, timeout=120,
            proxies={"http": None, "https": None}
        )
        if resp.status_code != 200:
            logger.warning(f"LLM优化返回错误 ({resp.status_code})：{resp.text[:200]}")
            return None

        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        if content:
            logger.info(f"LLM优化成功，生成长度: {len(content)} 字符")
            return content
        return None
    except Exception as e:
        logger.warning(f"LLM优化异常: {e}")
        return None


def _format_llm_cost(model, usage):
    if not usage:
        return "用量: 未知"
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    parts = []
    cost_parts = []
    pricing = RUNNINGHUB_LLM_PRICES.get(model, {})
    if prompt is not None and pricing.get("input"):
        cost = prompt / 1000 * pricing["input"]
        parts.append(f"输入: {prompt}t ({cost:.4f}¥)")
        cost_parts.append(cost)
    elif prompt is not None:
        parts.append(f"输入: {prompt}t")
    if completion is not None and pricing.get("output"):
        cost = completion / 1000 * pricing["output"]
        parts.append(f"输出: {completion}t ({cost:.4f}¥)")
        cost_parts.append(cost)
    elif completion is not None:
        parts.append(f"输出: {completion}t")
    if total is not None:
        parts.append(f"总计: {total}t")
    if cost_parts:
        parts.append(f"费用: ¥{sum(cost_parts):.6f}")
    if not parts:
        return "用量: 未知"
    return " | ".join(parts)

__all__ = [name for name in globals() if not name.startswith("__")]
