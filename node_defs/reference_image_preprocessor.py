from ..shared import *


class ReferenceImagePreprocessor:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片": ("IMAGE",),
                "角色": (REFERENCE_ROLE_OPTIONS, {"default": "服装/产品"}),
                "处理模式": (["自动", "不处理", "模糊人脸", "强力模糊人脸"], {"default": "自动"}),
                "像素化强度": ("INT", {"default": 8, "min": 2, "max": 30, "step": 1,
                                      "tooltip": "值越小越模糊，2最强，30最轻"}),
                "检测精度": ("FLOAT", {"default": 1.05, "min": 1.01, "max": 1.5, "step": 0.01}),
                "最小人脸尺寸": ("INT", {"default": 20, "min": 10, "max": 200, "step": 5}),
                "扩大范围": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("处理后图片", "处理说明")
    FUNCTION = "preprocess"
    CATEGORY = "API市场 / RunningHub"

    def preprocess(self, 图片, 角色, 处理模式, 像素化强度, 检测精度, 最小人脸尺寸, 扩大范围):
        role = 角色 or "跳过/未使用"
        mode = 处理模式 or "自动"
        should_blur = False
        if mode == "模糊人脸" or mode == "强力模糊人脸":
            should_blur = True
        elif mode == "自动" and role in REFERENCE_FACE_IGNORE_ROLES:
            should_blur = True

        if not should_blur:
            return (图片, f"未处理：角色={role}，处理模式={mode}")

        strength = 像素化强度
        if mode == "强力模糊人脸":
            strength = min(strength, 4)

        processed, face_count = _obfuscate_faces_tensor(
            图片,
            pixel_strength=strength,
            detection_precision=检测精度,
            min_face_size=最小人脸尺寸,
            padding_ratio=扩大范围,
        )
        if processed is 图片 and not _ensure_cv2_available():
            return (图片, "未处理：OpenCV不可用，无法检测人脸")
        return (processed, f"已处理：角色={role}，模式={mode}，模糊人脸={face_count}个，像素化强度={strength}")
