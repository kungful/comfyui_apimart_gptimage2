from ..shared import *


class FaceObfuscator:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片": ("IMAGE",),
                "模糊强度": ("INT", {"default": 10, "min": 2, "max": 30, "step": 1,
                                       "tooltip": "像素化程度：值越小人脸越模糊，2=最强，30=最轻"}),
                "检测精度": ("FLOAT", {"default": 1.05, "min": 1.01, "max": 1.5, "step": 0.01,
                                        "tooltip": "越小检测更多人脸(含误检)，越大只检测明显人脸"}),
                "最小人脸尺寸": ("INT", {"default": 20, "min": 10, "max": 200, "step": 5,
                                         "tooltip": "最小可检测人脸像素尺寸，小图可降低此值"}),
                "扩大范围": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.1,
                                      "tooltip": "在检测到的人脸区域外额外扩大的比例，确保覆盖整个头部"}),
            },
            "optional": {
                "跳过": ("BOOLEAN", {"default": False,
                                      "tooltip": "True=跳过处理直通原图；False=正常执行人脸模糊"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("处理后图片",)
    FUNCTION = "obfuscate"
    CATEGORY = "API市场 / RunningHub"

    def obfuscate(self, 图片, 模糊强度, 检测精度, 最小人脸尺寸, 扩大范围, 跳过=False):
        if 跳过 or 图片 is None:
            return (图片,)

        if not _ensure_cv2_available():
            logger.warning("[FaceObfuscator] OpenCV未安装，跳过人脸模糊处理")
            return (图片,)

        import cv2

        if 图片.dim() == 3:
            图片 = 图片.unsqueeze(0)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_profileface.xml'
        )

        processed = []
        total_faces = 0
        for i in range(图片.shape[0]):
            img_np = (图片[i].cpu().numpy() * 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            faces = list(face_cascade.detectMultiScale(
                img_gray, scaleFactor=检测精度, minNeighbors=3,
                minSize=(最小人脸尺寸, 最小人脸尺寸)
            )) + list(profile_cascade.detectMultiScale(
                img_gray, scaleFactor=检测精度, minNeighbors=3,
                minSize=(最小人脸尺寸, 最小人脸尺寸)
            ))
            total_faces += len(faces)

            for (x, y, w, h) in faces:
                pad = int(max(w, h) * 扩大范围)
                x1, y1 = max(0, x - pad), max(0, y - pad)
                x2, y2 = min(img_bgr.shape[1], x + w + pad), min(img_bgr.shape[0], y + h + pad)
                roi = img_bgr[y1:y2, x1:x2]
                if roi.size > 0:
                    h_r, w_r = roi.shape[:2]
                    tiny = cv2.resize(roi, (max(2, w_r // 模糊强度), max(2, h_r // 模糊强度)),
                                      interpolation=cv2.INTER_LINEAR)
                    pixelated = cv2.resize(tiny, (w_r, h_r), interpolation=cv2.INTER_NEAREST)
                    img_bgr[y1:y2, x1:x2] = pixelated

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            processed.append(torch.from_numpy(img_rgb.astype(np.float32) / 255.0).unsqueeze(0))

        logger.info(f"[FaceObfuscator] 检测到{total_faces}张人脸，模糊强度={模糊强度}，扩大范围={扩大范围}")
        result = torch.cat(processed, dim=0)
        return (result,)
