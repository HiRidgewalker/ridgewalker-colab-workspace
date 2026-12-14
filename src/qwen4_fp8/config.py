"""Qwen4-35B-A3B-FP8 工作流常量、路径模型、服务参数与领域异常."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

from setup_workspace import WORKSPACE_DIR, WorkspacePaths

DEFAULT_MODEL_REPO_ID = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_MODEL_DIR_NAME = "Qwen4-35B-A3B-FP8"
DEFAULT_SERVED_MODEL_NAME = "Qwen/Qwen4-35B-A3B-FP8"

MIN_REQUIRED_DISK_GB = 65.0
SINGLE_A100_40GB_THRESHOLD_GB = 42.0

DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 8000
DEFAULT_MAX_MODEL_LEN = 8192
DEFAULT_MAX_NUM_SEQS = 1
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
DEFAULT_CPU_OFFLOAD_GB = 0.0
DEFAULT_KV_CACHE_DTYPE: Literal["auto", "fp8"] = "auto"
DEFAULT_STARTUP_TIMEOUT_SECONDS = 600
DEFAULT_HEALTH_POLL_INTERVAL_SECONDS = 3.0
DEFAULT_STOP_TIMEOUT_SECONDS = 20.0

DEFAULT_CHAT_TIMEOUT_SECONDS = 300.0
DEFAULT_CHAT_TEMPERATURE = 0.7
DEFAULT_CHAT_MAX_TOKENS = 2048

LOCAL_MODELS_ROOT_DIR = Path("/content/models")
SERVER_STATE_FILE_PATH = Path("/content/qwen4_fp8_server.json")

REQUIRED_MODEL_CONFIG_FILE = "config.json"
TOKENIZER_CANDIDATE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
SAFETENSORS_INDEX_FILE = "model.safetensors.index.json"


class Qwen4WorkflowException(Exception):
    """Qwen4 工作流基础异常."""


class ModelNotPreparedException(Qwen4WorkflowException):
    """模型文件或 CPU 阶段准备清单缺失或不完整时抛出."""


class VllmServerException(Qwen4WorkflowException):
    """vLLM 服务启动、探测或停止失败时抛出."""


class ChatRequestException(Qwen4WorkflowException):
    """对话客户端请求本机 vLLM 接口失败时抛出."""


@dataclass(slots=True, frozen=True)
class Qwen4Paths:
    """Qwen4 模块在 Google Drive 与临时盘上的路径集合."""

    workspace_paths: WorkspacePaths
    model_dir: Path
    manifest_file: Path
    output_dir: Path
    serve_log_file: Path
    local_model_dir: Path
    server_state_file: Path

    @classmethod
    def from_workspace_dir(
        cls,
        workspace_dir: Path = WORKSPACE_DIR,
        model_dir_name: str = DEFAULT_MODEL_DIR_NAME,
        local_models_root: Path = LOCAL_MODELS_ROOT_DIR,
        server_state_file: Path = SERVER_STATE_FILE_PATH,
    ) -> "Qwen4Paths":
        """基于持久化工作区根目录构建 Qwen4 相关路径."""
        workspace_paths = WorkspacePaths.from_workspace_dir(workspace_dir)
        model_dir = workspace_paths.models_dir / model_dir_name
        output_dir = workspace_paths.outputs_dir / "qwen4_fp8"
        return cls(
            workspace_paths=workspace_paths,
            model_dir=model_dir,
            manifest_file=model_dir / "prepare_manifest.json",
            output_dir=output_dir,
            serve_log_file=output_dir / "serve.log",
            local_model_dir=local_models_root / model_dir_name,
            server_state_file=server_state_file,
        )


@dataclass(slots=True, frozen=True)
class PrepareManifest:
    """CPU 阶段模型下载与校验完成后的持久化状态清单."""

    repo_id: str
    local_dir: str
    safetensors_count: int
    total_size_bytes: int
    prepared_at_utc: str
    python_version: str
    hf_cache_verified: bool

    def to_json(self) -> str:
        """序列化为 UTF-8 JSON 字符串."""
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, raw_text: str, source_path: Path) -> "PrepareManifest":
        """从 JSON 文本解析准备清单.

        Raises:
            ModelNotPreparedException: 清单格式损坏或缺少必要字段时抛出.
        """
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ModelNotPreparedException(
                f"准备清单 JSON 格式无效: manifest_file={source_path}"
            ) from exc

        if not isinstance(payload, dict):
            raise ModelNotPreparedException(
                f"准备清单顶层结构非对象: manifest_file={source_path}"
            )

        required_keys = (
            "repo_id",
            "local_dir",
            "safetensors_count",
            "total_size_bytes",
            "prepared_at_utc",
            "python_version",
            "hf_cache_verified",
        )
        missing_keys = [key for key in required_keys if key not in payload]
        if missing_keys:
            missing_text = ",".join(missing_keys)
            raise ModelNotPreparedException(
                f"准备清单缺少必要字段: manifest_file={source_path}, missing={missing_text}"
            )

        return cls(
            repo_id=str(payload["repo_id"]),
            local_dir=str(payload["local_dir"]),
            safetensors_count=int(payload["safetensors_count"]),
            total_size_bytes=int(payload["total_size_bytes"]),
            prepared_at_utc=str(payload["prepared_at_utc"]),
            python_version=str(payload["python_version"]),
            hf_cache_verified=bool(payload["hf_cache_verified"]),
        )


@dataclass(slots=True, frozen=True)
class VllmServeConfig:
    """面向 Colab A100 40GB 的 vLLM 服务启动配置."""

    served_model_name: str = DEFAULT_SERVED_MODEL_NAME
    host: str = DEFAULT_SERVER_HOST
    port: int = DEFAULT_SERVER_PORT
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    max_num_seqs: int = DEFAULT_MAX_NUM_SEQS
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION
    cpu_offload_gb: float = DEFAULT_CPU_OFFLOAD_GB
    engram_cpu_offload: bool = True
    enforce_eager: bool = True
    kv_cache_dtype: Literal["auto", "fp8"] = DEFAULT_KV_CACHE_DTYPE
    enable_mtp: bool = False
    enable_prefix_caching: bool = True
    copy_to_local: bool = False
    startup_timeout_seconds: int = DEFAULT_STARTUP_TIMEOUT_SECONDS

    def validate(self) -> None:
        """校验服务启动参数取值范围.

        Raises:
            VllmServerException: 参数超出合法区间时抛出.
        """
        if not 1 <= self.port <= 65535:
            raise VllmServerException(f"服务端口超出有效范围: port={self.port}")
        if self.max_model_len <= 0:
            raise VllmServerException(
                f"最大上下文长度必须为正整数: max_model_len={self.max_model_len}"
            )
        if self.max_num_seqs <= 0:
            raise VllmServerException(
                f"最大并发序列数必须为正整数: max_num_seqs={self.max_num_seqs}"
            )
        if not 0.1 <= self.gpu_memory_utilization <= 0.99:
            raise VllmServerException(
                "显存利用率必须在 0.1 到 0.99 之间: "
                f"gpu_memory_utilization={self.gpu_memory_utilization}"
            )
        if self.cpu_offload_gb < 0:
            raise VllmServerException(
                f"CPU 权重卸载大小不能为负: cpu_offload_gb={self.cpu_offload_gb}"
            )
        if self.startup_timeout_seconds <= 0:
            raise VllmServerException(
                f"启动超时秒数必须为正整数: startup_timeout_seconds={self.startup_timeout_seconds}"
            )

    @property
    def base_url(self) -> str:
        """返回本机 OpenAI 兼容服务基础 URL."""
        return f"http://{self.host}:{self.port}"


@dataclass(slots=True, frozen=True)
class ServerProcessState:
    """记录本项目启动的 vLLM 后台服务运行态."""

    pid: int
    host: str
    port: int
    served_model_name: str
    model_path: str
    log_file: str
    started_at_utc: str

    @property
    def base_url(self) -> str:
        """返回当前运行服务的访问地址."""
        return f"http://{self.host}:{self.port}"

    def to_json(self) -> str:
        """序列化为 JSON 字符串."""
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, raw_text: str, source_path: Path) -> "ServerProcessState":
        """从状态文件 JSON 解析服务进程记录.

        Raises:
            VllmServerException: 状态文件损坏或缺少字段时抛出.
        """
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise VllmServerException(
                f"服务状态文件 JSON 格式无效: state_file={source_path}"
            ) from exc

        if not isinstance(payload, dict):
            raise VllmServerException(
                f"服务状态文件顶层结构非对象: state_file={source_path}"
            )

        required_keys = (
            "pid",
            "host",
            "port",
            "served_model_name",
            "model_path",
            "log_file",
            "started_at_utc",
        )
        missing_keys = [key for key in required_keys if key not in payload]
        if missing_keys:
            missing_text = ",".join(missing_keys)
            raise VllmServerException(
                f"服务状态文件缺少必要字段: state_file={source_path}, missing={missing_text}"
            )

        return cls(
            pid=int(payload["pid"]),
            host=str(payload["host"]),
            port=int(payload["port"]),
            served_model_name=str(payload["served_model_name"]),
            model_path=str(payload["model_path"]),
            log_file=str(payload["log_file"]),
            started_at_utc=str(payload["started_at_utc"]),
        )
