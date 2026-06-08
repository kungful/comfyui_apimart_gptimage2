from ..shared import *


class RunningHubLLMChat:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "模型": (RUNNINGHUB_LLM_MODELS, {"default": "deepseek/deepseek-v4-pro"}),
                "系统提示词": ("STRING", {
                    "multiline": True, "default": "",
                    "placeholder": "系统级指令（选填）"
                }),
                "用户消息": ("STRING", {
                    "multiline": True, "default": "",
                    "placeholder": "在此输入要发给LLM的消息..."
                }),
                "最大输出长度": ("INT", {"default": 2048, "min": 1, "max": 131072, "step": 1}),
                "温度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "Top_P": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "存在惩罚": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}),
                "频率惩罚": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}),
                "推理深度": (REASONING_EFFORT_OPTIONS, {"default": "none"}),
                "流式输出": ("BOOLEAN", {"default": False}),
                "种子值": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
                "随机种子": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("回复文本", "推理内容", "完整响应JSON", "费用信息")
    FUNCTION = "chat"
    CATEGORY = "API市场 / RunningHub"

    def chat(self, 模型, 系统提示词, 用户消息, 最大输出长度, 温度,
             Top_P, 存在惩罚, 频率惩罚, 推理深度, 流式输出,
             种子值, 随机种子):

        api_key = _get_runninghub_llm_api_key()

        if not 用户消息 or not 用户消息.strip():
            raise ValueError("用户消息是必填项。")
        if not 系统提示词:
            系统提示词 = ""

        seed = random.randint(0, 0xFFFFFFFF) if 随机种子 else 种子值

        messages = []
        if 系统提示词.strip():
            messages.append({"role": "system", "content": 系统提示词.strip()})
        messages.append({"role": "user", "content": 用户消息.strip()})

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
            "reply": reply_text,
            "reasoning": reasoning_text,
            "usage": usage,
        }, ensure_ascii=False, indent=2)

        cost_info = _format_llm_cost(模型, usage)

        balance = _query_runninghub_balance(api_key)
        if balance:
            coins = balance.get("remainCoins", "N/A")
            money = balance.get("remainMoney")
            currency = balance.get("currency", "CNY")
            cost_info += f" | RH币: {coins}"
            if money is not None:
                cost_info += f" | 钱包余额: {money} {currency}"

        return (reply_text or "", reasoning_text or "", full_response, cost_info)

    def _nonstream_chat(self, url, headers, payload):
        resp = requests.post(
            url, json=payload, headers=headers, timeout=120,
            proxies={"http": None, "https": None}
        )
        if resp.status_code != 200:
            try:
                data = resp.json()
                err = data.get("error", {}).get("message", data)
            except Exception:
                err = resp.text[:500]
            raise RuntimeError(f"LLM API错误 {resp.status_code}: {err}")
        data = resp.json()

        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = message.get("content", "")
        reasoning = message.get("reasoning_content", "")

        usage = data.get("usage", {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None})

        return content, reasoning, usage

    def _stream_chat(self, url, headers, payload):
        resp = requests.post(
            url, json=payload, headers=headers, timeout=120, stream=True,
            proxies={"http": None, "https": None}
        )
        if resp.status_code != 200:
            try:
                data = resp.json()
                err = data.get("error", {}).get("message", resp.text)
            except Exception:
                err = resp.text
            raise RuntimeError(f"LLM API错误 {resp.status_code}: {err}")

        full_content = ""
        full_reasoning = ""
        usage = {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
        buffer = ""

        for chunk in resp.iter_content(chunk_size=None, decode_unicode=True):
            if not chunk:
                continue
            buffer += chunk
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                        delta = event.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        reasoning = delta.get("reasoning_content", "")
                        if content:
                            full_content += content
                            logger.info(f"[{event.get('model', 'LLM')}] {content}")
                        if reasoning:
                            full_reasoning += reasoning
                            logger.info(f"[推理] {reasoning}")
                        if "usage" in event:
                            usage = event["usage"]
                    except json.JSONDecodeError:
                        pass

        return full_content, full_reasoning, usage
