from ..shared import *
from .grsai_provider import GrsaiProvider


class UnifiedImageGenerator:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "模型": (PROVIDER_OPTIONS, {"default": "GPT-Image-2 (官方渠道) [参考图≤16]"}),
                "提示词": ("STRING", {"multiline": True, "default": ""}),
                "画面比例": (SIZE_OPTIONS, {"default": "1:1"}),
                "分辨率": (RESOLUTION_OPTIONS, {"default": "1k"}),
                "生成数量": ("INT", {"default": 1, "min": 1, "max": 4}),
                "画质": (QUALITY_OPTIONS, {"default": "自动"}),
                "输出格式": (OUTPUT_FORMAT_OPTIONS, {"default": "png"}),
                "输出压缩": ("INT", {"default": 90, "min": 0, "max": 100}),
                "背景": (BACKGROUND_OPTIONS, {"default": "自动"}),
                "审核": (MODERATION_OPTIONS, {"default": "自动"}),
                "官方回退": ("BOOLEAN", {"default": False}),
                "谷歌搜索": ("BOOLEAN", {"default": False}),
                "谷歌图片搜索": ("BOOLEAN", {"default": False}),
                "轮询间隔": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 60.0, "step": 0.5}),
                "超时时间": ("INT", {"default": 300, "min": 30, "max": 900}),
            },
            "optional": {
                "图片链接": ("STRING", {
                    "multiline": True, "default": "",
                    "placeholder": "参考图片URL，每行一个。用于图生图。"
                }),
                "Webhook链接": ("STRING", {
                    "multiline": False, "default": "",
                    "placeholder": "Webhook地址。仅RunningHub使用。"
                }),
                "种子值": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
                "随机种子": ("BOOLEAN", {"default": False}),
                "LLM优化提示词": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "启用后使用LLM将原始提示词重写为结构化英文提示词（需RunningHub密钥，额外消耗LLM费用）"
                }),
                "LLM模型": (RUNNINGHUB_LLM_MODELS, {
                    "default": "bytedance/doubao-seed-2.0-pro",
                    "tooltip": "用于优化提示词的LLM模型（仅LLM优化启用时生效）"
                }),
                "遮罩链接": ("STRING", {
                    "multiline": False, "default": "",
                    "placeholder": "遮罩图片URL。仅GPT-Image-2官方渠道支持。白色=重绘区域，黑色=保留区域。"
                }),
                "遮罩图": ("MASK",),
                "参考图1": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("图片", "费用信息")
    OUTPUT_IS_LIST = (True, False)
    FUNCTION = "generate"
    CATEGORY = "API市场 / RunningHub / Grsai"

    def generate(self, 模型, 提示词, 画面比例, 分辨率, 生成数量, 画质,
                 输出格式, 输出压缩, 背景, 审核,
                 官方回退, 谷歌搜索, 谷歌图片搜索,
                  轮询间隔, 超时时间,
                  图片链接="", Webhook链接="", 种子值=0,
                 随机种子=False, LLM优化提示词=False,
                 LLM模型="bytedance/doubao-seed-2.0-pro",
                 遮罩链接="", 遮罩图=None,
                 参考图1=None,
                 **kwargs):
        API密钥 = _get_api_key(模型)
        if not 提示词 or not 提示词.strip():
            raise ValueError("提示词是必填项。")

        参考图片列表 = []
        参考图编号列表 = []
        if 参考图1 is not None:
            参考图片列表.append(参考图1)
            参考图编号列表.append(1)
        ref_items = [(k, v) for k, v in kwargs.items() if k.startswith("参考图") and v is not None]
        ref_items.sort(key=lambda x: int(re.search(r'(\d+)', x[0]).group(1)) if re.search(r'(\d+)', x[0]) else 0)
        for key, val in ref_items:
            num = int(re.search(r'(\d+)', key).group(1)) if re.search(r'(\d+)', key) else 0
            参考图片列表.append(val)
            参考图编号列表.append(num)

        if 参考图片列表 and 模型 == "Imagen-4.0 [不支持参考图]":
            raise ValueError(f"当前模型「{模型}」不支持参考图输入。请切换为支持参考图的模型，例如：\n"
                             "  - GPT-Image-2 (官方渠道) [参考图≤16]\n"
                             "  - GPT-Image-2 (非官方渠道) [参考图≤16]\n"
                             "  - Gemini-3.1-Flash (非官方) [参考图≤14]\n"
                             "  - 全能图片PRO-图生图-官方稳定版 [参考图≤10]\n"
                             "  - 全能图片V2-图生图-官方稳定版 [参考图≤14]")

        if 参考图片列表 and 模型 == "Grok-Imagine (文生图) [不支持参考图]":
            raise ValueError(f"当前模型「{模型}」不支持参考图输入。如需使用参考图，请切换为「Grok-Imagine (图生图) [参考图≤10]」")

        if 模型 == "Grok-Imagine (图生图) [参考图≤10]" and not 参考图片列表 and not (图片链接 and 图片链接.strip()):
            raise ValueError("图生图需要输入图片。请连接参考图片或填写图片链接。")

        if 参考图片列表 and "文生图" in 模型 and 模型 not in RH_IS_I2I:
            raise ValueError(f"当前模型「{模型}」是纯文生图模型，不支持参考图输入。\n"
                             f"如需使用参考图，请切换为对应的图生图模型：\n"
                             f"  - 全能图片PRO → 请选「全能图片PRO-图生图-官方稳定版 [参考图≤10]」\n"
                             f"  - 全能图片V2 → 请选「全能图片V2-图生图-官方稳定版 [参考图≤14]」")

        if 参考图片列表 and 模型 in RH_IS_I2I:
            rh_max = RH_MAX_REFS.get(模型, 10)
            if len(参考图片列表) > rh_max:
                logger.warning(f"[{模型}] 参考图数({len(参考图片列表)})超过上限({rh_max})，仅使用前{rh_max}张")
                参考图片列表 = 参考图片列表[:rh_max]

        if LLM优化提示词:
            rh_key = _get_api_key("全能图片PRO-文生图-低价渠道版")
            if rh_key:
                optimized = _optimize_prompt_via_llm(rh_key, 提示词, LLM模型)
                if optimized:
                    logger.info("已启用LLM提示词优化")
                    提示词 = optimized
            else:
                logger.warning("LLM优化提示词需要配置RunningHub密钥，已跳过")

        遮罩base64 = None
        if 遮罩图 is not None:
            遮罩base64 = _mask_to_base64(遮罩图)

        seed = random.randint(0, 0xFFFFFFFF) if 随机种子 else 种子值

        estimated = _estimate_cost(模型, 画面比例, 分辨率, 画质, 生成数量)
        logger.info(f"[{模型}] 预估费用: {estimated}")

        gen_start = time.time()
        if 模型 in APIMART_MODEL_MAP:
            images, actual_cost = self._run_apimart(
                模型, API密钥, 提示词, 画面比例, 分辨率, 生成数量, 画质,
                输出格式, 输出压缩, 背景, 审核,
                官方回退, 谷歌搜索, 谷歌图片搜索,
                轮询间隔, 超时时间, 参考图片列表, 图片链接,
                遮罩链接, 遮罩base64, seed)
        elif 模型 in RH_ENDPOINTS:
            images, actual_cost = self._run_runninghub(
                模型, API密钥, 提示词, 画面比例, 分辨率, 轮询间隔,
                超时时间, 参考图片列表, 图片链接, Webhook链接)
        elif 模型 in GRSAI_MODEL_MAP:
            images, actual_cost = GrsaiProvider.run_grsai(
                模型, API密钥, 提示词, 画面比例, 分辨率,
                生成数量, 轮询间隔, 超时时间,
                参考图片列表, 图片链接)
        else:
            raise ValueError(f"未知提供商: {模型}")
        gen_elapsed = time.time() - gen_start
        logger.info(f"[{模型}] ★ 总耗时: {gen_elapsed:.1f}s")

        cost_info = f"{estimated} | 耗时: {gen_elapsed:.1f}s"
        if actual_cost is not None:
            if 模型.startswith("全能图片"):
                cost_info += f" | 实际扣费: ¥{actual_cost:.2f} RMB"
            elif 模型.startswith("Grsai"):
                cost_info += f" | Token消耗: {int(actual_cost)}"
            else:
                cost_info += f" | 实际扣费: ${actual_cost:.4f} USD"

        if 模型 in APIMART_MODEL_MAP:
            balance = _query_apimart_balance(API密钥)
            if balance:
                if balance.get("unlimited_quota"):
                    cost_info += " | 余额: 无限额度"
                else:
                    cost_info += f" | 余额: ${balance['remain_balance']:.4f} USD"
        elif 模型.startswith("全能图片"):
            balance = _query_runninghub_balance(API密钥)
            if balance:
                coins = balance.get("remainCoins", "N/A")
                money = balance.get("remainMoney")
                currency = balance.get("currency", "CNY")
                cost_info += f" | RH币: {coins}"
                if money is not None:
                    cost_info += f" | 钱包余额: {money} {currency}"
        elif 模型.startswith("Grsai"):
            balance = _query_grsai_credits(API密钥)
            if balance:
                credits = balance.get("credits", "N/A")
                cost_info += f" | 积分余额: {credits}"

        logger.info(f"[{模型}] 费用信息: {cost_info}")
        return (images, cost_info)

    def _run_apimart(self, 模型, API密钥, 提示词, 画面比例, 分辨率, 生成数量, 画质,
                     输出格式, 输出压缩, 背景, 审核,
                     官方回退, 谷歌搜索, 谷歌图片搜索,
                      轮询间隔, 超时时间, 参考图片列表, 图片链接,
                      遮罩链接, 遮罩base64, seed):
        model = APIMART_MODEL_MAP[模型]
        is_gpt_official = "gpt-image-2-official" in model
        is_gpt_unofficial = model == "gpt-image-2"
        is_gemini = "gemini" in model
        is_imagen = "imagen" in model
        is_grok = "grok-imagine" in model
        is_grok_edit = "grok-imagine-1.0-edit" in model

        payload: Dict[str, Any] = {"model": model, "prompt": 提示词.strip()}

        if is_gpt_official:
            payload.update({"size": SIZE_MAP.get(画面比例, 画面比例), "resolution": 分辨率, "quality": QUALITY_MAP.get(画质, 画质),
                            "n": 生成数量, "output_format": 输出格式, "background": BACKGROUND_MAP.get(背景, 背景),
                            "moderation": MODERATION_MAP.get(审核, 审核)})
            if 输出格式 in ("jpeg", "webp"):
                payload["output_compression"] = 输出压缩
        elif is_gpt_unofficial:
            payload.update({"size": 画面比例, "resolution": 分辨率, "n": 1})
            if 官方回退:
                payload["official_fallback"] = True
        elif is_gemini:
            payload.update({"size": 画面比例, "n": 生成数量})
            res_key = 分辨率
            if 模型 == "Gemini-3.1-Flash (非官方) [参考图≤14]" or 模型 == "Gemini-3.1-Flash (官方) [参考图≤14]":
                res_map = {"1k": "1K", "2k": "2K", "4k": "4K"}
                res_key = res_map.get(分辨率, 分辨率)
            elif 模型 in ("Gemini-3-Pro (非官方) [参考图≤14]", "Gemini-3-Pro (官方) [参考图≤14]"):
                res_map = {"1k": "1K", "2k": "2K", "4k": "4K"}
                res_key = res_map.get(分辨率, 分辨率)
            payload["resolution"] = res_key
            if "official" not in 模型 and 官方回退:
                payload["official_fallback"] = True
            if 模型 == "Gemini-3.1-Flash (非官方) [参考图≤14]" or 模型 == "Gemini-3.1-Flash (官方) [参考图≤14]":
                if 谷歌搜索:
                    payload["google_search"] = True
                if 谷歌图片搜索:
                    payload["google_image_search"] = True
        elif is_imagen:
            payload.update({"size": 画面比例, "n": 1})
        elif is_grok and not is_grok_edit:
            if 画面比例 not in GROK_VALID_SIZES:
                raise ValueError(f"Grok-Imagine 仅支持比例: {sorted(GROK_VALID_SIZES)}。当前: {画面比例}")
            payload.update({"size": 画面比例, "n": 生成数量})
        elif is_grok_edit:
            payload.update({"n": 生成数量})

        url_list = []
        no_ref_models = is_imagen or (is_grok and not is_grok_edit)
        if not no_ref_models and 参考图片列表:
            for img_tensor in 参考图片列表:
                url_list.extend(_comfy_image_to_base64(img_tensor, fmt="JPEG"))
        if 图片链接 and 图片链接.strip() and not no_ref_models:
            url_list.extend([u.strip() for u in 图片链接.strip().split("\n") if u.strip()])
        if is_grok_edit:
            max_refs = 10
        elif is_gemini:
            max_refs = 14
        else:
            max_refs = 16
        if len(url_list) > max_refs:
            raise ValueError(f"最多 {max_refs} 张参考图，当前 {len(url_list)} 张。")
        if url_list:
            payload["image_urls"] = url_list
        if is_gpt_official:
            if 遮罩base64:
                payload["mask_url"] = 遮罩base64
            elif 遮罩链接 and 遮罩链接.strip():
                payload["mask_url"] = 遮罩链接.strip()
        if seed is not None:
            payload["seed"] = seed

        headers = {"Authorization": f"Bearer {API密钥}", "Content-Type": "application/json"}
        submit_url = APIMART_EDIT if is_grok_edit else APIMART_GENERATE
        submit_start = time.time()
        resp = _request_with_proxy_fallback(requests.post, submit_url, json=payload, headers=headers, timeout=60)
        submit_time = time.time() - submit_start
        logger.info(f"[APIMart] 提交耗时: {submit_time:.1f}s")
        resp_data = resp.json()
        logger.info(f"[APIMart] 提交响应: {json.dumps(resp_data, ensure_ascii=False)[:500]}")
        if resp.status_code != 200:
            err = resp_data.get("error", {})
            raise RuntimeError(f"API错误 {err.get('code', resp.status_code)}: {err.get('message', resp.text)}")
        tasks = resp_data.get("data", [])
        if not tasks:
            raise RuntimeError("响应中没有任务数据。")
        task_ids = [t["task_id"] for t in tasks if t.get("task_id")]
        if not task_ids:
            raise RuntimeError("未返回有效的task_id。")

        headers = {"Authorization": f"Bearer {API密钥}"}
        poll_start = time.time()
        pending = set(task_ids)
        completed_tasks: Dict[str, dict] = {}
        task_costs: Dict[str, float] = {}
        poll_count = 0
        _poll_logged_status = set()

        while pending and (time.time() - poll_start) < 超时时间:
            poll_count += 1
            if len(pending) > 1:
                resp = _request_with_proxy_fallback(requests.post, APIMART_BATCH, json={"task_ids": list(pending)},
                                     headers=headers, timeout=30)
                resp_batch = resp.json()
                for td in resp_batch.get("data", []):
                    tid = td.get("id"); st = td.get("status"); c = td.get("cost")
                    if st not in _poll_logged_status:
                        _poll_logged_status.add(st)
                        logger.info(f"[APIMart] 首次遇到任务状态: '{st}' (task_id={tid})")
                    if c is not None: task_costs[tid] = float(c)
                    if st == "completed":
                        completed_tasks[tid] = td; pending.discard(tid)
                        logger.info(f"[APIMart] 任务 {tid} 完成")
                    elif st == "failed":
                        logger.error(f"任务 {tid} 失败: {td.get('error', {}).get('message', '未知')}")
                        pending.discard(tid)
            else:
                tid = list(pending)[0]
                resp = _request_with_proxy_fallback(requests.get, APIMART_TASK.format(task_id=tid), headers=headers, timeout=30)
                td = resp.json().get("data", {})
                st = td.get("status"); c = td.get("cost")
                if st not in _poll_logged_status:
                    _poll_logged_status.add(st)
                    logger.info(f"[APIMart] 首次遇到任务状态: '{st}' (single poll, task_id={tid})")
                if c is not None: task_costs[tid] = float(c)
                if st == "completed":
                    completed_tasks[tid] = td; pending.discard(tid)
                    logger.info(f"[APIMart] 任务 {tid} 完成")
                elif st == "failed":
                    raise RuntimeError(f"任务 {tid} 失败: {td.get('error', {}).get('message', '未知')}")

            if pending:
                elapsed = time.time() - poll_start
                if poll_count <= 2:
                    sleep_time = 3.0
                elif elapsed < 120:
                    sleep_time = 5.0
                else:
                    sleep_time = 10.0
                logger.info(f"[APIMart] 第{poll_count}次轮询，{sleep_time:.1f}s后重试，已耗时{elapsed:.1f}s，剩余{len(pending)}个任务")
                time.sleep(sleep_time)

        poll_time = time.time() - poll_start
        logger.info(f"[APIMart] 轮询结束，耗时: {poll_time:.1f}s，共轮询{poll_count}次")

        dl_start = time.time()
        results: Dict[str, List[torch.Tensor]] = {}
        for tid in task_ids:
            if tid in completed_tasks:
                self._extract_images(completed_tasks[tid], results)
        all_imgs = []
        for tid in task_ids:
            all_imgs.extend(results.get(tid) or [])
        dl_time = time.time() - dl_start
        logger.info(f"[APIMart] 图片下载耗时: {dl_time:.1f}s")
        if not all_imgs:
            raise RuntimeError("未生成任何图片。")
        total_cost = sum(task_costs.values()) if task_costs else None
        return (all_imgs, total_cost)

    def _extract_images(self, task_data: dict, results: dict):
        tid = task_data.get("id")
        urls = []
        for img_obj in task_data.get("result", {}).get("images", []):
            urls.extend(img_obj.get("url", []))
        if not urls:
            return
        imgs = []
        with ThreadPoolExecutor(max_workers=min(len(urls), 4)) as pool:
            future_to_idx = {pool.submit(_download_image, url): i for i, url in enumerate(urls)}
            ordered = [None] * len(urls)
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                pil = future.result()
                if pil:
                    ordered[idx] = _pil_to_comfy(pil)
        for t in ordered:
            if t is not None:
                imgs.append(t)
        if imgs: results[tid] = imgs

    def _run_runninghub(self, 模型, API密钥, 提示词, 画面比例, 分辨率,
                        轮询间隔, 超时时间, 参考图片列表, 图片链接, Webhook链接):
        is_i2i = 模型 in RH_IS_I2I
        valid_ratios = RH_VALID_RATIOS_CONFIG.get(模型, RH_VALID_RATIOS)
        ultra = "Ultra" in 模型
        max_refs = RH_MAX_REFS.get(模型, 10)
        resolutions = RH_RESOLUTIONS.get(模型, ["1k", "2k", "4k"])

        if 分辨率 not in resolutions:
            raise ValueError(f"{模型} 仅支持分辨率: {resolutions}。当前: {分辨率}")
        if 画面比例 not in valid_ratios and 画面比例 != "自动":
            raise ValueError(f"{模型} 支持比例: {sorted(valid_ratios)}。当前: {画面比例}")

        all_urls: List[str] = []
        if 参考图片列表:
            for img_tensor in 参考图片列表:
                all_urls.extend(_upload_image_to_rh(API密钥, img_tensor))
        if 图片链接 and 图片链接.strip():
            all_urls.extend([u.strip() for u in 图片链接.strip().split("\n") if u.strip()])

        if is_i2i and not all_urls:
            raise ValueError("图生图需要输入图片。请连接参考图片或填写图片链接。")
        if len(all_urls) > max_refs:
            raise ValueError(f"最多 {max_refs} 张参考图，当前 {len(all_urls)} 张。")

        payload: Dict[str, Any] = {"prompt": 提示词.strip(), "resolution": 分辨率}
        if is_i2i:
            payload["imageUrls"] = all_urls
        if 画面比例 != "自动":
            payload["aspectRatio"] = 画面比例
        if Webhook链接 and Webhook链接.strip():
            payload["webhookUrl"] = Webhook链接.strip()

        endpoint = RH_ENDPOINTS[模型]
        headers = {"Authorization": f"Bearer {API密钥}", "Content-Type": "application/json"}
        rh_submit_start = time.time()
        resp = _request_with_proxy_fallback(requests.post, endpoint, json=payload, headers=headers, timeout=60)
        rh_submit_time = time.time() - rh_submit_start
        logger.info(f"[RunningHub] 提交耗时: {rh_submit_time:.1f}s")
        data = resp.json()
        task_id = data.get("taskId")
        if not task_id:
            err = data.get("errorMessage") or data.get("message") or resp.text
            raise RuntimeError(f"RH提交失败: {err}")

        logger.info(f"RH任务: {task_id}")
        rh_poll_start = time.time()
        while (time.time() - rh_poll_start) < 超时时间:
            qs = _request_with_proxy_fallback(requests.post, RH_QUERY, json={"taskId": task_id}, headers=headers, timeout=30)
            qd = qs.json()
            status = qd.get("status")
            if status == "SUCCESS":
                dl_start = time.time()
                downloaded = []
                for item in qd.get("results") or []:
                    url = item.get("url")
                    if url:
                        pil = _download_image(url)
                        if pil: downloaded.append(_pil_to_comfy(pil))
                dl_time = time.time() - dl_start
                rh_total = time.time() - rh_submit_start
                logger.info(f"[RunningHub] 下载: {dl_time:.1f}s | 总耗时: {rh_total:.1f}s")
                if not downloaded:
                    raise RuntimeError("RH任务已完成但未下载到图片。")
                cm = qd.get("usage", {}).get("consumeMoney")
                return (downloaded, float(cm) if cm is not None else None)
            elif status == "FAILED":
                raise RuntimeError(f"RH任务 {task_id} 失败: {qd.get('errorMessage', '未知')}")
            time.sleep(轮询间隔)
        raise RuntimeError(f"RH任务 {task_id} 超时 ({超时时间}s)。")
