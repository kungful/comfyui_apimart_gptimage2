import time
import json
from typing import List, Dict, Any, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import torch

from ..shared import (
    logger, _request_with_proxy_fallback, _comfy_image_to_base64,
    _download_image, _pil_to_comfy,
    GRSAI_MODEL_MAP, GRSAI_GENERATE, GRSAI_RESULT, GRSAI_BASE,
    GRSAI_MAX_REFS, GRSAI_NANO_VALID_RATIOS, GRSAI_NANO_EXTRA_RATIOS,
    GRSAI_IMAGE_SIZE_OPTIONS, GRSAI_NO_IMAGE_SIZE_MODELS,
)

DEFAULT_ASPECT_RATIO = "1:1"
DEFAULT_IMAGE_SIZE = "1K"


def _build_grsai_payload(
    model: str, prompt: str, aspect_ratio: str, resolution: str,
    ref_images: List[str]
) -> Dict[str, Any]:
    model_id = GRSAI_MODEL_MAP.get(model, model)
    payload: Dict[str, Any] = {
        "model": model_id,
        "prompt": prompt.strip(),
        "replyType": "async",
    }

    is_gpt = model_id.startswith("gpt-image-2")
    is_nano = model_id.startswith("nano-banana")

    if is_nano:
        if model_id.startswith("nano-banana-2"):
            valid_ratios = GRSAI_NANO_VALID_RATIOS | GRSAI_NANO_EXTRA_RATIOS
        else:
            valid_ratios = GRSAI_NANO_VALID_RATIOS

        if aspect_ratio == "自动":
            aspect_ratio = DEFAULT_ASPECT_RATIO
        if aspect_ratio not in valid_ratios:
            raise ValueError(
                f"[Grsai] {model_id} 不支持比例 {aspect_ratio}，"
                f"支持: {sorted(valid_ratios)}"
            )
        payload["aspectRatio"] = aspect_ratio

        if model_id not in GRSAI_NO_IMAGE_SIZE_MODELS:
            img_size = GRSAI_IMAGE_SIZE_OPTIONS.get(model_id, {}).get(resolution, resolution)
            if img_size:
                payload["imageSize"] = img_size

    elif is_gpt:
        if model_id == "gpt-image-2-vip":
            from ..shared import SIZE_RESOLUTION_PIXELS, _get_pixel_str
            pixel_str = _get_pixel_str(aspect_ratio, resolution)
            payload["aspectRatio"] = pixel_str
        else:
            if aspect_ratio == "自动":
                aspect_ratio = DEFAULT_ASPECT_RATIO
            payload["aspectRatio"] = aspect_ratio

    if ref_images:
        payload["images"] = ref_images

    return payload


class GrsaiProvider:

    @staticmethod
    def run_grsai(
        model: str, api_key: str, prompt: str,
        aspect_ratio: str, resolution: str, n: int,
        poll_interval: float, timeout: int,
        ref_image_tensors: List[torch.Tensor],
        image_urls_str: str,
    ) -> Tuple[List[torch.Tensor], Optional[float]]:
        max_refs = GRSAI_MAX_REFS.get(model, 10)
        url_list: List[str] = []

        if ref_image_tensors:
            for img_tensor in ref_image_tensors:
                url_list.extend(_comfy_image_to_base64(img_tensor, fmt="JPEG"))
        if image_urls_str and image_urls_str.strip():
            url_list.extend(
                [u.strip() for u in image_urls_str.strip().split("\n") if u.strip()]
            )

        if len(url_list) > max_refs:
            raise ValueError(
                f"[Grsai] 参考图数量 ({len(url_list)}) 超过上限 ({max_refs})"
            )

        payload = _build_grsai_payload(
            model, prompt, aspect_ratio, resolution, url_list
        )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        logger.info(f"[Grsai] 提交任务: {json.dumps({k: v for k, v in payload.items() if k != 'images'}, ensure_ascii=False)}")
        if url_list:
            logger.info(f"[Grsai] 参考图数量: {len(url_list)}")

        submit_start = time.time()
        resp = _request_with_proxy_fallback(
            requests.post, GRSAI_GENERATE, json=payload, headers=headers, timeout=60
        )
        submit_elapsed = time.time() - submit_start
        logger.info(f"[Grsai] 提交耗时: {submit_elapsed:.1f}s")

        resp_data = resp.json()
        logger.info(f"[Grsai] 提交响应: {json.dumps(resp_data, ensure_ascii=False)[:500]}")

        if resp.status_code == 400:
            error_msg = resp_data.get("error", str(resp_data))
            raise RuntimeError(f"[Grsai] 提交失败 ({resp.status_code}): {error_msg}")
        if resp.status_code != 200:
            raise RuntimeError(
                f"[Grsai] 提交失败 ({resp.status_code}): {resp.text[:500]}"
            )

        task_id = resp_data.get("id")
        if not task_id:
            raise RuntimeError(f"[Grsai] 未返回任务ID: {resp_data}")

        status = resp_data.get("status", "")
        if status == "failed":
            error = resp_data.get("error", "未知错误")
            raise RuntimeError(f"[Grsai] 任务提交即失败: {error}")
        if status == "violation":
            raise RuntimeError("[Grsai] 内容违规，任务被拒绝")

        logger.info(f"[Grsai] 任务ID: {task_id}，初始状态: {status}")

        poll_start = time.time()
        poll_count = 0
        result_data = None

        while (time.time() - poll_start) < timeout:
            poll_count += 1
            result_resp = _request_with_proxy_fallback(
                requests.get, GRSAI_RESULT, params={"id": task_id},
                headers=headers, timeout=30
            )
            result_data = result_resp.json()
            grsai_status = result_data.get("status", "")

            if grsai_status not in ("running",):
                logger.info(
                    f"[Grsai] 状态变更: '{grsai_status}' "
                    f"(进度: {result_data.get('progress', '?')})"
                )
            else:
                progress = result_data.get("progress", "?")
                logger.info(
                    f"[Grsai] 第{poll_count}次轮询，状态: running，"
                    f"进度: {progress}，已耗时: {time.time() - poll_start:.0f}s"
                )

            if grsai_status in ("succeeded", "failed", "violation"):
                break

            if poll_count <= 2:
                sleep_time = 3.0
            elif (time.time() - poll_start) < 120:
                sleep_time = 5.0
            else:
                sleep_time = 10.0
            time.sleep(sleep_time)

        poll_elapsed = time.time() - poll_start
        logger.info(
            f"[Grsai] 轮询结束，耗时: {poll_elapsed:.1f}s，"
            f"共轮询{poll_count}次"
        )

        if result_data is None:
            raise RuntimeError(f"[Grsai] 任务 {task_id} 超时 ({timeout}s)")

        grsai_status = result_data.get("status", "")
        if grsai_status == "failed":
            error = result_data.get("error", "未知错误")
            raise RuntimeError(f"[Grsai] 任务失败: {error}")
        if grsai_status == "violation":
            raise RuntimeError("[Grsai] 内容违规")

        results = result_data.get("results", [])
        if not results:
            raise RuntimeError("[Grsai] 任务完成但未返回图片")

        img_urls = []
        for r in results[:n]:
            url = r.get("url", "")
            if url:
                img_urls.append(url)

        if not img_urls:
            raise RuntimeError("[Grsai] 未获取到图片URL")

        dl_start = time.time()
        downloaded = []
        with ThreadPoolExecutor(max_workers=min(len(img_urls), 4)) as pool:
            future_to_url = {
                pool.submit(_download_image, url): url for url in img_urls
            }
            for future in as_completed(future_to_url):
                pil = future.result()
                if pil:
                    downloaded.append(_pil_to_comfy(pil))

        dl_elapsed = time.time() - dl_start
        total_elapsed = time.time() - submit_start
        logger.info(
            f"[Grsai] 下载: {dl_elapsed:.1f}s | "
            f"总耗时: {total_elapsed:.1f}s"
        )

        if not downloaded:
            raise RuntimeError("[Grsai] 未下载到任何图片")

        cost = None
        usage = result_data.get("usage", {})
        if usage:
            total_tokens = usage.get("total_tokens")
            if total_tokens is not None:
                cost = float(total_tokens)
                logger.info(f"[Grsai] Token消耗: {total_tokens}")

        return (downloaded, cost)
