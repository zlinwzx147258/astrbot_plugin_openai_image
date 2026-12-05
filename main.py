"""OpenAI 兼容生图插件 - AstrBot

- 文生图: POST {base_url}/v1/images/generations
- 图生图(编辑): POST {base_url}/v1/images/edits  (multipart)

触发方式:
- 指令 /draw <prompt>          (可附带或引用图片，作为参考图)
- LLM 工具 generate_image      (Agent 自主调用，自动检测当前消息中的参考图)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import traceback
from typing import Any

import aiohttp

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Image, Plain
from astrbot.api.message_components import Image as CompImage
from astrbot.api.message_components import Reply as CompReply
from astrbot.api.star import Context, Star, register
from astrbot.core.config.astrbot_config import AstrBotConfig


@register(
    "astrbot_plugin_openai_image",
    "zlinwzx147258",
    "通过 OpenAI 兼容协议生成/编辑图片，支持指令与 LLM Agent 调用",
    "0.2.0",
)
class OpenAIImagePlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self._bg_tasks: set[asyncio.Task] = set()

    async def initialize(self):
        """根据配置的模型动态调整 LLM 工具描述，让 Agent 知道当前模型的能力。"""
        try:
            mgr = self.context.get_llm_tool_manager()
            tool = mgr.get_func("generate_image") if mgr else None
            if tool is None:
                return
            extra = self._model_capability_hint()
            if extra:
                # 仅在原描述末尾追加，避免重复
                marker = "\n[模型能力提示]"
                base = (tool.description or "").split(marker)[0].rstrip()
                tool.description = f"{base}{marker} {extra}"
                logger.info(f"[OpenAIImage] 已根据模型 {self.config.get('model')} 调整工具描述")
        except Exception as e:
            logger.warning(f"[OpenAIImage] 调整工具描述失败: {e}")

    def _model_capability_hint(self) -> str:
        """根据当前模型返回给 LLM 的能力提示。"""
        model = (self.config.get("model") or "").lower()
        # gpt-image-2 / image2 / gpt-image-1 等新一代模型支持自然语言、多语言、长指令
        if "image-2" in model or "image2" in model:
            return (
                "当前生图模型为 gpt-image-2，原生支持自然语言（中文也可），"
                "无需翻译成英文，可使用长且口语化的描述，并能很好地遵循对图像中文字、"
                "数量、空间关系、风格的精细要求。直接将用户的自然语言意图传给 prompt 即可，"
                "不要为了'优化'而过度改写或缩短。图生图时，描述希望对参考图的修改即可。"
            )
        if "image-1" in model or "image1" in model:
            return (
                "当前生图模型为 gpt-image-1，支持自然语言（含中文），可遵循较复杂的指令，"
                "对图像中的文字渲染较好。可直接传用户原意，无需翻译为英文。"
            )
        if "dall-e-3" in model or "dalle-3" in model:
            return (
                "当前生图模型为 DALL·E 3，建议使用英文描述以获得最佳效果，"
                "需包含主体、风格、构图、光照等细节；不支持图生图（edits）。"
            )
        return ""


    # ---------------- URL ----------------

    def _base(self) -> str:
        base = (self.config.get("base_url") or "https://api.openai.com/v1").rstrip("/")
        if not base.endswith("/v1"):
            base = base + "/v1"
        return base

    # ---------------- payload ----------------

    def _common_fields(self) -> dict[str, Any]:
        model = self.config.get("model") or "gpt-image-1"
        size = self.config.get("size") or "1024x1024"
        quality = self.config.get("quality") or "auto"
        out: dict[str, Any] = {"model": model}
        if size and size != "auto":
            out["size"] = size
        if quality and quality != "auto":
            out["quality"] = quality
        return out

    def _build_generation_payload(self, prompt: str) -> dict[str, Any]:
        payload = self._common_fields()
        payload["prompt"] = prompt
        payload["n"] = 1
        # gpt-image-* 默认返回 b64_json，且不接受 response_format 参数
        if not payload["model"].startswith("gpt-image"):
            payload["response_format"] = "b64_json"
        return payload

    # ---------------- 网络 ----------------

    def _headers(self) -> dict[str, str] | None:
        api_key = self.config.get("api_key") or ""
        if not api_key:
            return None
        return {"Authorization": f"Bearer {api_key}"}

    def _timeout(self) -> aiohttp.ClientTimeout:
        raw = self.config.get("timeout")
        try:
            total = int(raw) if raw not in (None, "", 0, "0") else 60
        except (TypeError, ValueError):
            total = 60
        # 同步放宽各子阶段超时，避免任一子阶段提前触发
        return aiohttp.ClientTimeout(
            total=total,
            connect=min(30, total),
            sock_connect=min(30, total),
            sock_read=total,
        )

    async def _post_json(self, url: str, payload: dict) -> tuple[dict | None, str | None]:
        headers = self._headers()
        if headers is None:
            return None, "未配置 API Key"
        headers["Content-Type"] = "application/json"
        timeout = self._timeout()
        logger.info(f"[OpenAIImage] POST {url} (timeout total={timeout.total}s)")
        try:
            async with aiohttp.ClientSession(timeout=timeout) as s:
                async with s.post(url, json=payload, headers=headers) as resp:
                    text = await resp.text()
                    if resp.status != 200:
                        msg = self._parse_error(text) or f"HTTP {resp.status}"
                        logger.error(f"[OpenAIImage] API 错误 {resp.status}: {text[:500]}")
                        return None, msg
                    try:
                        return json.loads(text), None
                    except Exception:
                        return None, "响应不是合法 JSON"
        except asyncio.TimeoutError:
            return None, "请求超时，请稍后重试"
        except Exception as e:
            logger.error(f"[OpenAIImage] 请求异常: {e}\n{traceback.format_exc()}")
            return None, f"请求异常: {e}"

    async def _post_multipart(
        self, url: str, fields: dict[str, Any], image_bytes: list[bytes]
    ) -> tuple[dict | None, str | None]:
        headers = self._headers()
        if headers is None:
            return None, "未配置 API Key"
        try:
            form = aiohttp.FormData()
            for k, v in fields.items():
                form.add_field(k, str(v))
            # OpenAI: 单图用 image=@file；多图用多次 image[]=@file
            if len(image_bytes) == 1:
                form.add_field(
                    "image",
                    io.BytesIO(image_bytes[0]),
                    filename="ref.png",
                    content_type="image/png",
                )
            else:
                for i, b in enumerate(image_bytes):
                    form.add_field(
                        "image[]",
                        io.BytesIO(b),
                        filename=f"ref_{i}.png",
                        content_type="image/png",
                    )

            timeout = self._timeout()
            logger.info(
                f"[OpenAIImage] POST(multipart) {url} (timeout total={timeout.total}s, refs={len(image_bytes)})"
            )
            async with aiohttp.ClientSession(timeout=timeout) as s:
                async with s.post(url, data=form, headers=headers) as resp:
                    text = await resp.text()
                    if resp.status != 200:
                        msg = self._parse_error(text) or f"HTTP {resp.status}"
                        logger.error(
                            f"[OpenAIImage] edits API 错误 {resp.status}: {text[:500]}"
                        )
                        return None, msg
                    try:
                        return json.loads(text), None
                    except Exception:
                        return None, "响应不是合法 JSON"
        except asyncio.TimeoutError:
            return None, "请求超时，请稍后重试"
        except Exception as e:
            logger.error(f"[OpenAIImage] 请求异常: {e}\n{traceback.format_exc()}")
            return None, f"请求异常: {e}"

    @staticmethod
    def _parse_error(text: str) -> str | None:
        try:
            obj = json.loads(text)
            err = obj.get("error") if isinstance(obj, dict) else None
            if isinstance(err, dict):
                return err.get("message") or err.get("code")
            if isinstance(err, str):
                return err
        except Exception:
            pass
        return None

    async def _extract_image(
        self, data: dict
    ) -> tuple[bytes | None, str | None]:
        items = data.get("data") if isinstance(data, dict) else None
        if not items:
            return None, "响应中未找到 data 字段"
        item = items[0]
        if item.get("b64_json"):
            try:
                return base64.b64decode(item["b64_json"]), None
            except Exception as e:
                return None, f"base64 解码失败: {e}"
        if item.get("url"):
            try:
                async with aiohttp.ClientSession(timeout=self._timeout()) as s:
                    async with s.get(item["url"]) as resp:
                        if resp.status != 200:
                            return None, f"下载图片失败 HTTP {resp.status}"
                        return await resp.read(), None
            except Exception as e:
                return None, f"下载图片失败: {e}"
        return None, "响应中没有 b64_json 也没有 url"

    # ---------------- 高层 ----------------

    async def _generate(self, prompt: str) -> tuple[bytes | None, str | None]:
        url = f"{self._base()}/images/generations"
        data, err = await self._post_json(url, self._build_generation_payload(prompt))
        if err:
            return None, err
        return await self._extract_image(data)

    async def _edit(
        self, prompt: str, ref_images: list[bytes]
    ) -> tuple[bytes | None, str | None]:
        url = f"{self._base()}/images/edits"
        fields = self._common_fields()
        fields["prompt"] = prompt
        fields["n"] = 1
        if not fields["model"].startswith("gpt-image"):
            fields["response_format"] = "b64_json"
        data, err = await self._post_multipart(url, fields, ref_images)
        if err:
            return None, err
        return await self._extract_image(data)

    # ---------------- 参考图收集 ----------------

    async def _download(self, url: str) -> bytes | None:
        try:
            async with aiohttp.ClientSession(timeout=self._timeout()) as s:
                async with s.get(url) as resp:
                    if resp.status != 200:
                        logger.warning(
                            f"[OpenAIImage] 下载参考图失败 HTTP {resp.status}: {url[:120]}"
                        )
                        return None
                    return await resp.read()
        except Exception as e:
            logger.warning(f"[OpenAIImage] 下载参考图异常: {e}")
            return None

    async def _read_image_component(self, comp: CompImage) -> bytes | None:
        # url 优先；某些平台 file 也是 url；本地路径则读文件
        src = getattr(comp, "url", None) or getattr(comp, "file", None)
        if not src or not isinstance(src, str):
            return None
        if src.startswith(("http://", "https://")):
            return await self._download(src)
        # file:// URI -> 本地路径
        if src.startswith("file://"):
            from urllib.parse import unquote, urlparse
            p = urlparse(src)
            # Windows: //H:/... 或 ///H:/...，path 可能是 /H:/astrbot/...
            local_path = unquote(p.path)
            if local_path.startswith("/") and len(local_path) > 2 and local_path[2] == ":":
                local_path = local_path[1:]
            src = local_path
        # 本地路径
        try:
            with open(src, "rb") as f:
                return f.read()
        except Exception as e:
            logger.warning(f"[OpenAIImage] 读取本地参考图失败: {e}")
            return None

    @staticmethod
    def _normalize_to_png(data: bytes) -> bytes:
        """将参考图统一转为标准 PNG（兼容 GIF 动图提取首帧、WebP 等），避免上游报 Invalid image data。"""
        try:
            from PIL import Image as PILImage

            with PILImage.open(io.BytesIO(data)) as im:
                if im.format == "PNG" and not getattr(im, "is_animated", False):
                    return data
                if getattr(im, "is_animated", False) and getattr(im, "n_frames", 1) > 1:
                    im.seek(0)
                mode = "RGBA" if im.mode in ("RGBA", "LA", "PA", "P") else "RGB"
                converted = im.convert(mode)
                out = io.BytesIO()
                converted.save(out, format="PNG")
                return out.getvalue()
        except Exception as e:
            logger.warning(f"[OpenAIImage] 参考图转码 PNG 失败，将使用原始字节: {e}")
            return data

    async def _collect_reference_images(
        self, event: AstrMessageEvent
    ) -> list[bytes]:
        """从消息中收集参考图：直接附图 + 引用消息中的图。"""
        imgs: list[bytes] = []
        if not event.message_obj or not event.message_obj.message:
            return imgs

        max_refs = int(self.config.get("max_reference_images") or 4)
        max_size_mb = int(self.config.get("max_reference_size_mb") or 10)
        max_bytes = max_size_mb * 1024 * 1024

        async def _try_add(comp: CompImage):
            if len(imgs) >= max_refs:
                return
            data = await self._read_image_component(comp)
            if not data:
                return
            if len(data) > max_bytes:
                logger.info(
                    f"[OpenAIImage] 跳过过大参考图 ({len(data)/1024/1024:.1f}MB > {max_size_mb}MB)"
                )
                return
            imgs.append(self._normalize_to_png(data))

        for comp in event.message_obj.message:
            if isinstance(comp, CompImage):
                await _try_add(comp)
            elif isinstance(comp, CompReply) and getattr(comp, "chain", None):
                for sub in comp.chain:
                    if isinstance(sub, CompImage):
                        await _try_add(sub)
        return imgs

    # ---------------- 指令 ----------------

    @filter.command("draw")
    async def draw_command(self, event: AstrMessageEvent):
        """/draw <prompt> 生成图片，可附带或引用图片作为参考图。"""
        raw = (event.message_str or "").strip()
        parts = raw.split(maxsplit=1)
        prompt = parts[1].strip() if len(parts) > 1 else ""
        if not prompt:
            yield event.plain_result("用法: /draw <图片描述>（可附带/引用图片作为参考）")
            return

        refs = await self._collect_reference_images(event)
        mode = "图生图" if refs else "文生图"
        tip = f"🎨 正在{mode}（参考图 {len(refs)} 张）：{prompt[:40]}..." if refs else f"🎨 正在生成图片：{prompt[:40]}..."
        yield event.plain_result(tip)

        if refs:
            img_bytes, err = await self._edit(prompt, refs)
        else:
            img_bytes, err = await self._generate(prompt)

        if err:
            yield event.plain_result(f"❌ 生图失败：{err}")
            return
        yield event.chain_result(
            [Plain(f"已根据『{prompt}』生成"), Image.fromBytes(img_bytes)]
        )

    # ---------------- LLM 工具 ----------------

    @filter.llm_tool(name="generate_image")
    async def generate_image(
        self, event: AstrMessageEvent, prompt: str, image_path: str = ""
    ):
        """调用 OpenAI 生图模型生成一张全新的图片。当用户要求"画"、"生成图片"、"draw"、"来张图"、"画一张"等任何创作类图片请求时，必须优先使用此工具，不要使用代码解释器去网上下载现成图片。如果用户在消息中附带了或引用了图片，会自动作为参考图进行图生图（编辑/再创作）。

        Args:
            prompt(string): 图片的详细描述。建议英文以获得更好效果，应包含主体、风格、构图、光照等细节。当存在参考图时，应描述希望对参考图进行的修改或风格转换。
            image_path(string): 可选。本地参考图片的绝对路径（例如使用代码解释器从 GIF 抽取的某一帧图片路径）。如果提供，将优先使用该图片作为参考图。
        """
        if not (self.config.get("enable_llm_tool", True)):
            yield event.plain_result("LLM 生图工具已被管理员禁用")
            return

        prompt = (prompt or "").strip()
        if not prompt:
            yield event.plain_result("生图失败：未提供描述")
            return

        refs: list[bytes] = []
        image_path = (image_path or "").strip()
        if image_path:
            try:
                with open(image_path, "rb") as f:
                    refs = [self._normalize_to_png(f.read())]
            except Exception as e:
                logger.warning(f"[OpenAIImage] 读取指定 image_path 失败 ({image_path}): {e}")

        # 若未指定 image_path 或读取失败，则从消息上下文自动收集参考图
        if not refs:
            refs = await self._collect_reference_images(event)
        task = asyncio.create_task(
            self._bg_generate_and_send(prompt, refs, event.unified_msg_origin)
        )
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        # yield 一个字符串作为 tool result 给 LLM（非 MessageEventResult 会被 runner 当工具返回值）
        mode = f"图生图（{len(refs)} 张参考图）" if refs else "文生图"
        yield (
            f"[generate_image OK] 已成功提交{mode}任务，prompt={prompt[:120]!r}。"
            f"图片正在后台生成，可能需要数十秒到几分钟，完成后会以独立的消息推送给用户，"
            f"你不需要也无法等待结果。请简短地告知用户'图片正在生成中，请稍候'，"
            f"不要重复调用本工具，不要尝试用其他方式（如代码解释器）下载图片。"
        )

    async def _bg_generate_and_send(
        self,
        prompt: str,
        refs: list[bytes],
        unified_msg_origin: str,
    ) -> None:
        """后台执行生图并主动推送到会话，规避 AstrBot 60s 工具超时。"""
        from astrbot.api.event import MessageChain
        import os
        import tempfile
        import time
        try:
            logger.info(f"[OpenAIImage] 后台任务启动: refs={len(refs)} prompt={prompt[:60]!r}")
            if refs:
                img_bytes, err = await self._edit(prompt, refs)
            else:
                img_bytes, err = await self._generate(prompt)
            if err:
                logger.error(f"[OpenAIImage] 生图失败: {err}")
                await self.context.send_message(
                    unified_msg_origin,
                    MessageChain().message(f"❌ 生图失败：{err}"),
                )
                return

            # 保存到临时文件，使用 file_image 避免直接附加组件的兼容问题
            tmp_dir = tempfile.gettempdir()
            file_path = os.path.join(
                tmp_dir, f"openai_img_{int(time.time())}_{id(img_bytes) & 0xffff:x}.png"
            )
            with open(file_path, "wb") as f:
                f.write(img_bytes)
            logger.info(
                f"[OpenAIImage] 生图成功，保存到 {file_path} ({len(img_bytes)} bytes)，准备推送"
            )

            prefix = (
                f"已根据『{prompt[:60]}』生成（参考图 {len(refs)} 张）"
                if refs
                else f"已根据『{prompt[:60]}』生成"
            )
            chain = MessageChain().message(prefix).file_image(file_path)
            await self.context.send_message(unified_msg_origin, chain)
            logger.info("[OpenAIImage] 已推送图片消息")

            # 把生成的图片写回当前会话历史，让 LLM 下一轮对话能看见
            await self._record_image_to_history(unified_msg_origin, prompt, img_bytes)
        except Exception as e:
            logger.error(f"[OpenAIImage] 后台生图失败: {e}\n{traceback.format_exc()}")
            try:
                await self.context.send_message(
                    unified_msg_origin,
                    MessageChain().message(f"❌ 生图后台异常：{e}"),
                )
            except Exception:
                pass

    async def _record_image_to_history(
        self, unified_msg_origin: str, prompt: str, img_bytes: bytes
    ) -> None:
        """把生成的图片以 multimodal user message 形式追加到会话历史，让 LLM 下次对话能看到。"""
        try:
            conv_mgr = self.context.conversation_manager
            cid = await conv_mgr.get_curr_conversation_id(unified_msg_origin)
            if not cid:
                logger.info("[OpenAIImage] 无活跃会话，跳过历史回写")
                return
            conv = await conv_mgr.get_conversation(unified_msg_origin, cid)
            if not conv:
                return
            try:
                history = json.loads(conv.history) if conv.history else []
            except Exception:
                history = []

            b64 = base64.b64encode(img_bytes).decode("ascii")
            data_url = f"data:image/png;base64,{b64}"
            # OpenAI 兼容的 multimodal 消息格式
            history.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"[系统消息] generate_image 工具已成功生成图片，prompt={prompt[:120]!r}。"
                                "下面这张图片即是生成结果，已发送给用户。"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            )
            await conv_mgr.update_conversation(
                unified_msg_origin, conversation_id=cid, history=history
            )
            logger.info(
                f"[OpenAIImage] 已将生成图回写会话历史 cid={cid[:8]}.. (history len={len(history)})"
            )
        except Exception as e:
            logger.warning(f"[OpenAIImage] 回写会话历史失败: {e}")

    async def terminate(self):
        logger.info("[OpenAIImage] 插件已卸载")
