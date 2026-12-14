"""Qwen4-35B-A3B-FP8 终端多轮流式对话客户端，退出时默认停止本项目 vLLM 服务."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import httpx

from setup_workspace import ColabWorkspace, WORKSPACE_DIR
from src.qwen4_fp8.config import (
    ChatRequestException,
    DEFAULT_CHAT_MAX_TOKENS,
    DEFAULT_CHAT_TEMPERATURE,
    DEFAULT_CHAT_TIMEOUT_SECONDS,
    DEFAULT_MODEL_DIR_NAME,
    DEFAULT_SERVED_MODEL_NAME,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    Qwen4Paths,
)
from src.qwen4_fp8.serve import VllmService

SSE_DATA_PREFIX = "data:"
SSE_DONE_MARKER = "[DONE]"


@dataclass(slots=True, frozen=True)
class ChatMessage:
    """单条 OpenAI 兼容对话消息."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(slots=True, frozen=True)
class ChatStreamChunk:
    """单次流式增量输出，区分思考内容与正文回复."""

    reasoning_delta: str
    content_delta: str


class QwenChatClient:
    """封装本机 vLLM OpenAI 兼容 HTTP 接口的流式对话客户端."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        timeout_seconds: float = DEFAULT_CHAT_TIMEOUT_SECONDS,
    ) -> None:
        """初始化 HTTP 对话客户端."""
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self._http_client = httpx.Client(timeout=timeout_seconds)

    def __enter__(self) -> "QwenChatClient":
        """支持 with 上下文管理以确定性释放连接."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """退出上下文时关闭底层 HTTP 连接池."""
        self.close()

    def close(self) -> None:
        """关闭底层 HTTP 客户端."""
        self._http_client.close()

    def check_server_ready(self) -> None:
        """检查本机 vLLM 服务及目标模型是否可用.

        Raises:
            ChatRequestException: 服务不可达、返回错误状态码或未加载目标模型时抛出.
        """
        models_url = f"{self.base_url}/v1/models"
        try:
            response = self._http_client.get(models_url)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ChatRequestException(
                "无法连接本机 vLLM 服务，请先执行 serve.py start: "
                f"base_url={self.base_url}, model={self.model_name}"
            ) from exc

        model_entries = payload.get("data", [])
        loaded_ids = [
            str(entry["id"])
            for entry in model_entries
            if isinstance(entry, dict) and "id" in entry
        ]
        if self.model_name not in loaded_ids:
            loaded_text = ",".join(loaded_ids) if loaded_ids else "none"
            raise ChatRequestException(
                "vLLM 服务未加载目标模型: "
                f"expected={self.model_name}, loaded={loaded_text}, base_url={self.base_url}"
            )

    def stream_reply(
        self,
        messages: list[ChatMessage],
        temperature: float = DEFAULT_CHAT_TEMPERATURE,
        max_tokens: int = DEFAULT_CHAT_MAX_TOKENS,
    ) -> Iterator[ChatStreamChunk]:
        """以流式 SSE 方式请求模型补全并逐块产出增量文本.

        Raises:
            ChatRequestException: 网络异常、服务返回非 200 状态或流数据解析失败时抛出.
        """
        endpoint = f"{self.base_url}/v1/chat/completions"
        request_body = {
            "model": self.model_name,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        try:
            with self._http_client.stream("POST", endpoint, json=request_body) as response:
                if response.status_code != 200:
                    raise ChatRequestException(
                        "vLLM 对话请求返回非正常状态码: "
                        f"status_code={response.status_code}, model={self.model_name}"
                    )

                for raw_line in response.iter_lines():
                    chunk = self._parse_sse_line(raw_line)
                    if chunk is None:
                        continue
                    yield chunk
        except httpx.HTTPError as exc:
            raise ChatRequestException(
                "调用本机 vLLM 流式接口失败: "
                f"endpoint={endpoint}, model={self.model_name}"
            ) from exc

    def _parse_sse_line(self, raw_line: str) -> ChatStreamChunk | None:
        line = raw_line.strip()
        if not line or not line.startswith(SSE_DATA_PREFIX):
            return None

        payload_text = line[len(SSE_DATA_PREFIX) :].strip()
        if payload_text == SSE_DONE_MARKER:
            return None

        try:
            payload = json.loads(payload_text)
        except json.JSONDecodeError as exc:
            raise ChatRequestException(
                f"流式响应 JSON 解析失败: model={self.model_name}"
            ) from exc

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return None

        delta = choices[0].get("delta", {})
        if not isinstance(delta, dict):
            return None

        reasoning_raw = delta.get("reasoning_content") or delta.get("reasoning") or ""
        content_raw = delta.get("content") or ""
        if not reasoning_raw and not content_raw:
            return None
        return ChatStreamChunk(
            reasoning_delta=str(reasoning_raw),
            content_delta=str(content_raw),
        )


def parse_args() -> argparse.Namespace:
    """解析终端对话命令行参数."""
    parser = argparse.ArgumentParser(
        description="连接本机 vLLM 服务与 Qwen4-35B-A3B-FP8 进行多轮流式对话。"
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=WORKSPACE_DIR,
        help="Google Drive 持久化工作区目录。",
    )
    parser.add_argument(
        "--model-dir-name",
        default=DEFAULT_MODEL_DIR_NAME,
        help=f"Drive models/ 下的模型子目录名（默认 {DEFAULT_MODEL_DIR_NAME}）。",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"vLLM 服务基础地址（默认自动读取服务状态文件，否则 http://{DEFAULT_SERVER_HOST}:{DEFAULT_SERVER_PORT}）。",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"请求使用的模型名称（默认自动读取服务状态文件，否则 {DEFAULT_SERVED_MODEL_NAME}）。",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="可选：会话系统提示词。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_CHAT_TEMPERATURE,
        help=f"采样温度（默认 {DEFAULT_CHAT_TEMPERATURE}）。",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_CHAT_MAX_TOKENS,
        help=f"单轮最大生成 token 数（默认 {DEFAULT_CHAT_MAX_TOKENS}）。",
    )
    parser.add_argument(
        "--hide-thinking",
        action="store_true",
        help="隐藏思考过程（reasoning_content），仅显示最终回答。",
    )
    parser.add_argument(
        "--keep-server",
        action="store_true",
        help="退出对话时保留本项目托管的 vLLM 服务（默认退出即自动停服）。",
    )
    return parser.parse_args()


def _initial_messages(system_prompt: str | None) -> list[ChatMessage]:
    if not system_prompt:
        return []
    return [ChatMessage(role="system", content=system_prompt)]


def _run_interactive_loop(
    client: QwenChatClient,
    system_prompt: str | None,
    temperature: float,
    max_tokens: int,
    show_thinking: bool,
) -> None:
    history = _initial_messages(system_prompt)
    print(f"已连接模型：{client.model_name}（{client.base_url}）")
    print("输入内容回车开始对话；命令：/reset 清空上下文，/history 查看轮数，/exit 退出。")

    while True:
        try:
            user_text = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n收到退出信号，准备结束对话。")
            return

        if not user_text:
            continue

        match user_text:
            case "/exit" | "/quit":
                return
            case "/reset":
                history = _initial_messages(system_prompt)
                print("已清空当前对话历史。")
                continue
            case "/history":
                user_turns = sum(1 for msg in history if msg.role == "user")
                print(f"当前已累计对话轮数：{user_turns}")
                continue

        history.append(ChatMessage(role="user", content=user_text))
        reply_parts: list[str] = []
        in_thinking_block = False
        printed_answer_header = False

        try:
            for chunk in client.stream_reply(
                messages=history,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                if chunk.reasoning_delta and show_thinking:
                    if not in_thinking_block:
                        print("\n[思考] ", end="", flush=True)
                        in_thinking_block = True
                    print(chunk.reasoning_delta, end="", flush=True)

                if chunk.content_delta:
                    if not printed_answer_header:
                        prefix = "\n\nQwen4> " if in_thinking_block else "Qwen4> "
                        print(prefix, end="", flush=True)
                        printed_answer_header = True
                    print(chunk.content_delta, end="", flush=True)
                    reply_parts.append(chunk.content_delta)
            print()
        except KeyboardInterrupt:
            print("\n已中断本轮生成。")
            history.pop()
            continue
        except ChatRequestException as exc:
            print(f"\n请求失败：{exc}")
            history.pop()
            continue

        assistant_reply = "".join(reply_parts).strip()
        if assistant_reply:
            history.append(ChatMessage(role="assistant", content=assistant_reply))
        else:
            history.pop()


def main() -> None:
    """启动终端多轮对话，并在退出时按默认策略停止本项目 vLLM 服务."""
    args = parse_args()
    workspace = ColabWorkspace(workspace_dir=args.workspace_dir)
    paths = Qwen4Paths.from_workspace_dir(
        workspace_dir=args.workspace_dir,
        model_dir_name=args.model_dir_name,
    )
    service = VllmService(workspace=workspace, paths=paths)
    running_state = service.load_running_state()

    default_url = (
        running_state.base_url
        if running_state is not None
        else f"http://{DEFAULT_SERVER_HOST}:{DEFAULT_SERVER_PORT}"
    )
    default_model = (
        running_state.served_model_name
        if running_state is not None
        else DEFAULT_SERVED_MODEL_NAME
    )
    base_url = args.base_url or default_url
    model_name = args.model or default_model

    try:
        with QwenChatClient(base_url=base_url, model_name=model_name) as client:
            client.check_server_ready()
            _run_interactive_loop(
                client=client,
                system_prompt=args.system_prompt,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                show_thinking=not args.hide_thinking,
            )
    finally:
        if args.keep_server:
            print("已按 --keep-server 保留本项目 vLLM 服务，稍后可执行 serve.py stop 停止。")
        else:
            stopped = service.stop()
            if stopped:
                print("已自动停止本项目托管的 vLLM 服务进程。")
            print(
                "重要提醒：停止进程不等于释放 Colab GPU 分配，结束使用后请手动断开/删除 GPU 运行时或切回 CPU。"
            )


if __name__ == "__main__":
    main()
