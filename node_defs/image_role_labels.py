from ..shared import *


class ImageRoleLabels:

    @classmethod
    def INPUT_TYPES(cls):
        optional_fields = {}
        for i in range(1, 17):
            optional_fields[f"角色{i}"] = (REFERENCE_ROLE_OPTIONS, {"default": "跳过/未使用"})
            optional_fields[f"优先级{i}"] = (REFERENCE_PRIORITY_OPTIONS, {"default": "自动"})
            note_ph = "例如：只参考红色运动内衣，不参考模特脸" if i == 1 else ""
            optional_fields[f"备注{i}"] = ("STRING", {"default": "", "placeholder": note_ph})
            legacy_ph = "兼容旧版：如 服装参考 / 面部参考 / 动作参考，可留空" if i == 1 else ""
            optional_fields[f"标签{i}"] = ("STRING", {"default": "", "placeholder": legacy_ph})
        return {
            "required": {
                "提示词": ("STRING", {"multiline": True, "default": "", "placeholder": "在此输入你的提示词..."}),
                "冲突策略": (REFERENCE_CONFLICT_OPTIONS, {"default": "严格绑定"}),
            },
            "optional": {
                **optional_fields,
                "自定义约束规则": ("STRING", {
                    "multiline": True,
                    "default": DEFAULT_REFERENCE_CUSTOM_RULES,
                    "placeholder": "可在默认规则基础上修改；也可以全删后写自己的一套规则。"
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("提示词",)
    FUNCTION = "combine"
    CATEGORY = "API市场 / RunningHub"

    def combine(self, 提示词, 冲突策略="严格绑定", **kwargs):
        items = []
        legacy_labels = []
        for i in range(1, 17):
            role = kwargs.get(f"角色{i}", "跳过/未使用") or "跳过/未使用"
            priority = kwargs.get(f"优先级{i}", "自动") or "自动"
            note = (kwargs.get(f"备注{i}", "") or "").strip()
            legacy_label = (kwargs.get(f"标签{i}", "") or "").strip()
            legacy_labels.append(legacy_label)
            if role != "跳过/未使用" or note or legacy_label:
                if role == "跳过/未使用":
                    role = _infer_reference_role(legacy_label or note)
                items.append({
                    "slot": i,
                    "role": role,
                    "priority": priority,
                    "note": note,
                    "legacy_label": legacy_label,
                })
        custom_rules = (kwargs.get("自定义约束规则", "") or "").strip()
        if items:
            manifest = _build_structured_reference_block(items, 冲突策略, custom_rules)
            if manifest:
                return (manifest + "\n" + 提示词,)
        if any(legacy_labels):
            manifest = _build_image_role_block(legacy_labels, len(legacy_labels), custom_rules)
            if manifest:
                return (manifest + "\n" + 提示词,)
        return (提示词,)
