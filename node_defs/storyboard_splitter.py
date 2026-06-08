from ..shared import *


class StoryboardSplitter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "LLM分镜文本": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "LLM输出的分镜文本，支持编号/JSON/无序列表格式"
                }),
                "起始编号": ("INT", {"default": 1, "min": 0, "max": 9999, "step": 1}),
                "保留空行": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("分镜JSON", "分镜摘要", "场景总数")
    FUNCTION = "split_storyboard"
    CATEGORY = "API市场 / RunningHub"

    _item_pattern = re.compile(r"^(?:\s*(?:[-*+]\s*)?(?:#?\s*)?(?:scene\s*)?(\d{1,4})\s*[\.?:\)]\s*)(.+)$", re.IGNORECASE)

    @classmethod
    def _clean_text(cls, text):
        return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()

    @classmethod
    def _extract_json_items(cls, text):
        items = []
        try:
            data = json.loads(text)
        except Exception:
            return items

        if isinstance(data, dict):
            for key in ("scenes", "storyboard", "items", "shots", "frames", "list"):
                if key in data and isinstance(data[key], list):
                    data = data[key]
                    break
            else:
                data = [data]

        if not isinstance(data, list):
            return items

        for idx, item in enumerate(data, start=1):
            if isinstance(item, str):
                item_text = item.strip()
                if item_text:
                    items.append({"index": idx, "text": item_text})
                continue
            if not isinstance(item, dict):
                continue
            index = item.get("index", item.get("id", item.get("scene", item.get("shot", idx))))
            try:
                index = int(index)
            except Exception:
                index = idx
            parts = []
            for key in ("title", "caption", "text", "prompt", "content", "scene", "shot", "description"):
                value = item.get(key)
                if value:
                    parts.append(str(value).strip())
            if not parts:
                parts = [json.dumps(item, ensure_ascii=False)]
            items.append({"index": index, "text": " ".join(part for part in parts if part).strip()})
        return items

    @classmethod
    def _extract_numbered_blocks(cls, text):
        items = []
        current = None
        for raw_line in text.split("\n"):
            stripped = raw_line.strip()
            if not stripped:
                continue
            match = cls._item_pattern.match(stripped)
            if match:
                if current and current.get("text"):
                    items.append(current)
                current = {"index": int(match.group(1)), "text": match.group(2).strip()}
                continue
            if current is None:
                current = {"index": None, "text": stripped}
            else:
                current["text"] += " " + stripped
        if current and current.get("text"):
            items.append(current)
        return items

    @classmethod
    def _extract_bullet_blocks(cls, text):
        items = []
        current = None
        for raw_line in text.split("\n"):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith(("-", "*", "+")):
                if current and current.get("text"):
                    items.append(current)
                current = {"index": None, "text": stripped.lstrip("-*+ ").strip()}
            else:
                if current is None:
                    current = {"index": None, "text": stripped}
                else:
                    current["text"] += " " + stripped
        if current and current.get("text"):
            items.append(current)
        return items

    @classmethod
    def _normalize_items(cls, items, start_index):
        normalized = []
        next_index = start_index
        for item in items:
            item_text = (item.get("text") or "").strip()
            if not item_text:
                continue
            index = item.get("index")
            if index is None:
                index = next_index
            try:
                index = int(index)
            except Exception:
                index = next_index
            normalized.append({"index": index, "text": item_text})
            next_index = index + 1
        return normalized

    def split_storyboard(self, LLM分镜文本, 起始编号, 保留空行):
        text = self._clean_text(LLM分镜文本)
        if not text:
            return ("[]", "", 0)

        items = self._extract_json_items(text)
        if not items:
            items = self._extract_numbered_blocks(text)
        if not items:
            items = self._extract_bullet_blocks(text)
        if not items and 保留空行:
            items = [{"index": 起始编号, "text": text}]

        normalized = self._normalize_items(items, 起始编号)
        if not normalized and text:
            normalized = [{"index": 起始编号, "text": text}]

        summary = "\n".join(f"{item['index']}. {item['text']}" for item in normalized)
        return (json.dumps(normalized, ensure_ascii=False, indent=2), summary, len(normalized))
