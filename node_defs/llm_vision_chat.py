from ..shared import *
from .llm_chat import RunningHubLLMChat


class RunningHubLLMVisionChat(RunningHubLLMChat):

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "模型": (RUNNINGHUB_LLM_VISION_MODELS, {"default": "google/gemini-3.5-flash"}),
                "系统提示词": ("STRING", {
                    "multiline": True, "default": "",
                    "placeholder": "系统级指令（选填）"
                }),
                "用户消息": ("STRING", {
                    "multiline": True, "default": "请描述这张图片。",
                    "placeholder": "输入要结合图片发送给LLM的问题..."
                }),
                "最大输出长度": ("INT", {"default": 2048, "min": 1, "max": 131072, "step": 1}),
                "温度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "Top_P": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "存在惩罚": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}),
                "频率惩罚": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}),
                "推理深度": (REASONING_EFFORT_OPTIONS, {"default": "none"}),
                "流式输出": ("BOOLEAN", {"default": False}),
                "图片格式": (["PNG", "JPEG"], {"default": "PNG"}),
                "JPEG质量": ("INT", {"default": 85, "min": 1, "max": 100, "step": 1}),
                "最多图片数": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
                "种子值": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
                "随机种子": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "图片": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("回复文本", "推理内容", "完整响应JSON", "费用信息")
    FUNCTION = "chat_with_image"
    CATEGORY = "API市场 / RunningHub"

    def chat_with_image(self, 模型, 系统提示词, 用户消息, 最大输出长度, 温度,
                        Top_P, 存在惩罚, 频率惩罚, 推理深度, 流式输出,
                        图片格式, JPEG质量, 最多图片数, 种子值, 随机种子, 图片=None):

        api_key = _get_runninghub_llm_api_key()

        if not 用户消息:
            用户消息 = ""
        if not 系统提示词:
            系统提示词 = ""

        image_urls = []
        if 图片 is not None:
            image_urls = _comfy_image_to_base64(图片, fmt=图片格式, quality=JPEG质量)[:最多图片数]

        user_text = 用户消息.strip()
        if not user_text and not image_urls:
            raise ValueError("用户消息或图片至少需要提供一个。")

        seed = random.randint(0, 0xFFFFFFFF) if 随机种子 else 种子值

        messages = []
        if 系统提示词.strip():
            messages.append({"role": "system", "content": 系统提示词.strip()})

        if image_urls:
            content = []
            if user_text:
                content.append({"type": "text", "text": user_text})
            for image_url in image_urls:
                content.append({"type": "image_url", "image_url": {"url": image_url}})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": user_text})

        payload = {
            "model": 模型,
            "messages": messages,
            "max_tokens": 最大输出长度,
            "temperature": 温度,
            "top_p": Top_P,
            "presence_penalty": 存在惩罚,
            "frequency_penalty": 频率惩罚,
            "seed": seed,
            "stream": 流式输出,
            "reasoning_effort": 推理深度,
        }
        if 流式输出:
            payload["stream_options"] = {"include_usage": True}

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        url = f"{RUNNINGHUB_LLM_BASE}/chat/completions"

        if 流式输出:
            reply_text, reasoning_text, usage = self._stream_chat(url, headers, payload)
        else:
            reply_text, reasoning_text, usage = self._nonstream_chat(url, headers, payload)

        full_response = json.dumps({
            "model": 模型,
            "image_count": len(image_urls),
            "reply": reply_text,
            "reasoning": reasoning_text,
            "usage": usage,
        }, ensure_ascii=False, indent=2)

        cost_info = _format_llm_cost(模型, usage)
        if image_urls:
            cost_info = f"{cost_info} | 图片: {len(image_urls)}张"

        balance = _query_runninghub_balance(api_key)
        if balance:
            coins = balance.get("remainCoins", "N/A")
            money = balance.get("remainMoney")
            currency = balance.get("currency", "CNY")
            cost_info += f" | RH币: {coins}"
            if money is not None:
                cost_info += f" | 钱包余额: {money} {currency}"

        return (reply_text or "", reasoning_text or "", full_response, cost_info)
