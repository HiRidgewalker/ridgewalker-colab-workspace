"""Qwen4-35B-A3B-FP8 GPU 阶段 vLLM 服务启动、探测与停止脚本."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import time

import httpx

from setup_workspace import ColabWorkspace, WORKSPACE_DIR
from src.qwen4_fp8.config import (
    DEFAULT_CPU_OFFLOAD_GB,
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_HEALTH_POLL_INTERVAL_SECONDS,
    DEFAULT_KV_CACHE_DTYPE,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MAX_NUM_SEQS,
    DEFAULT_MODEL_DIR_NAME,
    DEFAULT_SERVED_MODEL_NAME,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    DEFAULT_STARTUP_TIMEOUT_SECONDS,
    DEFAULT_STOP_TIMEOUT_SECONDS,
    ModelNotPreparedException,
    PrepareManifest,
    Qwen4Paths,
    SINGLE_A100_40GB_THRESHOLD_GB,
    ServerProcessState,
    VllmServeConfig,
    VllmServerException,
)
from src.qwen4_fp8.prepare import BYTES_PER_GIB, ModelPreparer

LOCAL_COPY_EXTRA_BUFFER_GB = 5.0
HEALTH_REQUEST_TIMEOUT_SECONDS = 5.0
LOG_TAIL_LINE_COUNT = 40
NVIDIA_SMI_QUERY = "name,memory.total,compute_cap"


@dataclass(slots=True, frozen=True)
class HardwareProfile:
    """GPU 运行时硬件探测快照."""

    gpu_name: str
    gpu_vram_gb: float
    compute_cap: str
    host_ram_gb: float | None


class VllmService:
    """负责校验已准备模型并托管本机 vLLM OpenAI 兼容服务."""

    def __init__(self, workspace: ColabWorkspace, paths: Qwen4Paths) -> None:
        """初始化 vLLM 服务控制器."""
        self.workspace = workspace
        self.paths = paths

    def probe_hardware(self) -> HardwareProfile:
        """通过 nvidia-smi 与系统内存信息探测当前 GPU 硬件规格.

        Raises:
            VllmServerException: 未检测到可用 NVIDIA GPU 或探测失败时抛出.
        """
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi is None:
            raise VllmServerException(
                "未检测到 nvidia-smi，请确认当前已切换至 Colab GPU 运行时: command=nvidia-smi"
            )

        command = [
            nvidia_smi,
            f"--query-gpu={NVIDIA_SMI_QUERY}",
            "--format=csv,noheader,nounits",
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            raise VllmServerException(
                "GPU 探测失败，请确认 Colab GPU 运行时已正常挂载显卡: "
                f"returncode={result.returncode}"
            )

        first_gpu_line = result.stdout.strip().splitlines()[0]
        parts = [part.strip() for part in first_gpu_line.split(",")]
        if len(parts) < 3:
            raise VllmServerException(
                f"无法解析 nvidia-smi 输出: raw_output={first_gpu_line}"
            )

        gpu_name = parts[0]
        gpu_vram_gb = float(parts[1]) / 1024.0
        compute_cap = parts[2]
        host_ram_gb = self._read_host_ram_gb()
        return HardwareProfile(
            gpu_name=gpu_name,
            gpu_vram_gb=gpu_vram_gb,
            compute_cap=compute_cap,
            host_ram_gb=host_ram_gb,
        )

    def require_prepared_model(self) -> PrepareManifest:
        """校验 Drive 挂载及 CPU 阶段已准备好的模型与清单，禁止自动重新下载.

        Raises:
            ModelNotPreparedException: 清单或模型权重缺失或不完整时抛出.
        """
        self.workspace.ensure_drive_mounted()
        self.workspace.initialize_directories()
        self.paths.output_dir.mkdir(parents=True, exist_ok=True)

        if not self.paths.manifest_file.is_file():
            raise ModelNotPreparedException(
                "未找到 CPU 阶段准备清单，请切回 CPU 运行时按 CPU_PREPARE.md 下载校验模型: "
                f"manifest_file={self.paths.manifest_file}"
            )

        manifest_text = self.paths.manifest_file.read_text(encoding="utf-8")
        manifest = PrepareManifest.from_json(manifest_text, self.paths.manifest_file)

        preparer = ModelPreparer(
            workspace=self.workspace,
            paths=self.paths,
            repo_id=manifest.repo_id,
        )
        preparer.verify_local_model()
        return manifest

    def prepare_model_path(
        self,
        manifest: PrepareManifest,
        copy_to_local: bool,
    ) -> Path:
        """返回供 vLLM 加载的模型目录；开启本地复制时先同步到 /content 临时盘."""
        if not copy_to_local:
            return self.paths.model_dir

        local_root = self.paths.local_model_dir.parent
        local_root.mkdir(parents=True, exist_ok=True)
        required_gb = (
            manifest.total_size_bytes / BYTES_PER_GIB + LOCAL_COPY_EXTRA_BUFFER_GB
        )
        usage = shutil.disk_usage(local_root)
        free_gb = usage.free / BYTES_PER_GIB
        if free_gb < required_gb and not self.paths.local_model_dir.is_dir():
            raise VllmServerException(
                "/content 临时盘剩余空间不足，无法复制模型副本，请去掉 --copy-to-local 直接从 Drive 加载: "
                f"local_root={local_root}, free_gb={free_gb:.2f}, required_gb={required_gb:.2f}"
            )

        self._sync_directory_to_local(self.paths.model_dir, self.paths.local_model_dir)
        return self.paths.local_model_dir

    def build_serve_command(
        self,
        model_path: Path,
        config: VllmServeConfig,
        vllm_binary: str = "vllm",
        extra_args: list[str] | None = None,
    ) -> list[str]:
        """组装面向 Colab A100 40GB 的 vllm serve 启动命令."""
        config.validate()
        command = [
            vllm_binary,
            "serve",
            str(model_path),
            "--served-model-name",
            config.served_model_name,
            "--trust-remote-code",
            "--host",
            config.host,
            "--port",
            str(config.port),
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            str(config.max_model_len),
            "--max-num-seqs",
            str(config.max_num_seqs),
            "--gpu-memory-utilization",
            f"{config.gpu_memory_utilization:.2f}",
            "--kv-cache-dtype",
            config.kv_cache_dtype,
        ]
        if config.enable_prefix_caching:
            command.append("--enable-prefix-caching")
        if config.enforce_eager:
            command.append("--enforce-eager")
        if config.engram_cpu_offload:
            engram_json = json.dumps({"cpu_offload": True})
            command.extend(["--engram-config", engram_json])
        if config.cpu_offload_gb > 0:
            command.extend(["--cpu-offload-gb", f"{config.cpu_offload_gb:g}"])
        if config.enable_mtp:
            mtp_json = json.dumps({"method": "mtp", "num_speculative_tokens": 3})
            command.extend(["--speculative-config", mtp_json])
        if extra_args:
            command.extend(extra_args)
        return command

    def start(
        self,
        config: VllmServeConfig,
        extra_args: list[str] | None = None,
    ) -> ServerProcessState:
        """校验环境与模型后后台启动 vLLM 服务并等待健康检查通过.

        Raises:
            ModelNotPreparedException: CPU 阶段模型未准备完成时抛出.
            VllmServerException: 硬件缺失、vllm 未安装、进程提前退出或超时未就绪时抛出.
        """
        config.validate()
        existing = self.load_running_state()
        if existing is not None:
            return existing

        manifest = self.require_prepared_model()
        hardware = self.probe_hardware()
        vllm_binary = self._require_vllm_binary()

        self._print_hardware_summary(hardware, config)
        model_path = self.prepare_model_path(
            manifest=manifest,
            copy_to_local=config.copy_to_local,
        )
        command = self.build_serve_command(
            model_path=model_path,
            config=config,
            vllm_binary=vllm_binary,
            extra_args=extra_args,
        )

        self.paths.serve_log_file.parent.mkdir(parents=True, exist_ok=True)
        self.paths.server_state_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"启动命令：{shlex.join(command)}")
        print(f"服务日志：{self.paths.serve_log_file}")

        with self.paths.serve_log_file.open("w", encoding="utf-8") as log_handle:
            process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        state = ServerProcessState(
            pid=process.pid,
            host=config.host,
            port=config.port,
            served_model_name=config.served_model_name,
            model_path=str(model_path),
            log_file=str(self.paths.serve_log_file),
            started_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.paths.server_state_file.write_text(
            state.to_json() + "\n",
            encoding="utf-8",
        )

        try:
            self._wait_until_ready(
                process=process,
                state=state,
                timeout_seconds=config.startup_timeout_seconds,
            )
        except VllmServerException:
            self.stop()
            raise

        return state

    def load_running_state(self) -> ServerProcessState | None:
        """读取当前运行中的本机服务状态；若进程已退出则清理陈旧状态文件."""
        if not self.paths.server_state_file.is_file():
            return None

        raw_text = self.paths.server_state_file.read_text(encoding="utf-8")
        state = ServerProcessState.from_json(raw_text, self.paths.server_state_file)
        if not self._is_pid_alive(state.pid):
            self.paths.server_state_file.unlink(missing_ok=True)
            return None
        return state

    def is_http_ready(self, base_url: str, served_model_name: str) -> bool:
        """检查 vLLM 的 /health 与 /v1/models 是否已就绪."""
        try:
            with httpx.Client(timeout=HEALTH_REQUEST_TIMEOUT_SECONDS) as client:
                health_resp = client.get(f"{base_url}/health")
                if health_resp.status_code != 200:
                    return False
                models_resp = client.get(f"{base_url}/v1/models")
                if models_resp.status_code != 200:
                    return False
                payload = models_resp.json()
        except (httpx.HTTPError, ValueError):
            return False

        model_entries = payload.get("data", [])
        if not isinstance(model_entries, list):
            return False
        return any(
            isinstance(item, dict) and item.get("id") == served_model_name
            for item in model_entries
        )

    def stop(self, timeout_seconds: float = DEFAULT_STOP_TIMEOUT_SECONDS) -> bool:
        """停止由本项目启动的 vLLM 后台服务并清理状态文件."""
        if not self.paths.server_state_file.is_file():
            return False

        raw_text = self.paths.server_state_file.read_text(encoding="utf-8")
        state = ServerProcessState.from_json(raw_text, self.paths.server_state_file)
        was_running = self._is_pid_alive(state.pid)

        if was_running:
            self._terminate_process_group(state.pid, timeout_seconds=timeout_seconds)

        self.paths.server_state_file.unlink(missing_ok=True)
        return was_running

    def _require_vllm_binary(self) -> str:
        vllm_binary = shutil.which("vllm")
        if vllm_binary is None:
            raise VllmServerException(
                "未找到 vllm CLI，请先在 GPU 运行时执行 uv sync --extra cpu --extra gpu: "
                "command=vllm"
            )
        return vllm_binary

    def _read_host_ram_gb(self) -> float | None:
        meminfo_path = Path("/proc/meminfo")
        if not meminfo_path.is_file():
            return None
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                tokens = line.split()
                if len(tokens) >= 2 and tokens[1].isdigit():
                    return int(tokens[1]) / (1024.0 * 1024.0)
        return None

    def _print_hardware_summary(
        self,
        hardware: HardwareProfile,
        config: VllmServeConfig,
    ) -> None:
        ram_text = (
            f"{hardware.host_ram_gb:.1f} GiB"
            if hardware.host_ram_gb is not None
            else "未知"
        )
        print(
            f"硬件探测：GPU={hardware.gpu_name} ({hardware.gpu_vram_gb:.1f} GiB, "
            f"SM {hardware.compute_cap}), Host RAM={ram_text}"
        )
        if hardware.gpu_vram_gb <= SINGLE_A100_40GB_THRESHOLD_GB:
            print(
                "提示：当前为 <=40GB 单卡显存环境，已启用保守配置 "
                f"(engram_cpu_offload={config.engram_cpu_offload}, "
                f"enforce_eager={config.enforce_eager}, "
                f"max_model_len={config.max_model_len}, "
                f"cpu_offload_gb={config.cpu_offload_gb})；"
                "若启动时出现 CUDA OOM，可调大 --cpu-offload-gb（如 8 或 12）或降低 --max-model-len。"
            )

    def _sync_directory_to_local(self, source_dir: Path, target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        for source_file in source_dir.rglob("*"):
            if not source_file.is_file():
                continue
            relative_path = source_file.relative_to(source_dir)
            if ".cache" in relative_path.parts:
                continue
            target_file = target_dir / relative_path
            target_file.parent.mkdir(parents=True, exist_ok=True)
            if (
                target_file.is_file()
                and target_file.stat().st_size == source_file.stat().st_size
            ):
                continue
            shutil.copy2(source_file, target_file)

    def _wait_until_ready(
        self,
        process: subprocess.Popen[bytes],
        state: ServerProcessState,
        timeout_seconds: int,
    ) -> None:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            exit_code = process.poll()
            if exit_code is not None:
                log_tail = self._read_log_tail()
                raise VllmServerException(
                    "vLLM 进程在就绪前提前退出: "
                    f"pid={state.pid}, returncode={exit_code}, "
                    f"log_file={state.log_file}\n--- 日志尾部 ---\n{log_tail}"
                )

            if self.is_http_ready(state.base_url, state.served_model_name):
                return

            time.sleep(DEFAULT_HEALTH_POLL_INTERVAL_SECONDS)

        log_tail = self._read_log_tail()
        raise VllmServerException(
            "等待 vLLM 服务就绪超时: "
            f"pid={state.pid}, timeout_seconds={timeout_seconds}, "
            f"log_file={state.log_file}\n--- 日志尾部 ---\n{log_tail}"
        )

    def _read_log_tail(self) -> str:
        if not self.paths.serve_log_file.is_file():
            return "(日志文件不存在)"
        lines = self.paths.serve_log_file.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
        return "\n".join(lines[-LOG_TAIL_LINE_COUNT:])

    def _is_pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _terminate_process_group(self, pid: int, timeout_seconds: float) -> None:
        self._send_signal(pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if not self._is_pid_alive(pid):
                return
            time.sleep(0.5)

        if self._is_pid_alive(pid):
            self._send_signal(pid, signal.SIGKILL)

    def _send_signal(self, pid: int, sig: signal.Signals) -> None:
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                return


def build_arg_parser() -> argparse.ArgumentParser:
    """构建 GPU 阶段服务管理 CLI 参数解析器."""
    parser = argparse.ArgumentParser(
        description="在 Colab A100 40GB GPU 运行时启动、查看和停止 Qwen4-35B-A3B-FP8 vLLM 服务。"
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

    subparsers = parser.add_subparsers(dest="action", required=True)

    start_parser = subparsers.add_parser("start", help="启动后台 vLLM 服务。")
    start_parser.add_argument("--served-model-name", default=DEFAULT_SERVED_MODEL_NAME)
    start_parser.add_argument("--host", default=DEFAULT_SERVER_HOST)
    start_parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    start_parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help=f"最大上下文长度（默认 {DEFAULT_MAX_MODEL_LEN}）。",
    )
    start_parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=DEFAULT_MAX_NUM_SEQS,
        help=f"最大并发序列数（默认 {DEFAULT_MAX_NUM_SEQS}）。",
    )
    start_parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEMORY_UTILIZATION,
        help=f"显存利用率上限（默认 {DEFAULT_GPU_MEMORY_UTILIZATION}）。",
    )
    start_parser.add_argument(
        "--cpu-offload-gb",
        type=float,
        default=DEFAULT_CPU_OFFLOAD_GB,
        help="可选：将指定 GiB 的骨干权重卸载到主机内存（A100 40GB 若 OOM 可尝试 8 或 12）。",
    )
    start_parser.add_argument(
        "--disable-engram-cpu-offload",
        action="store_true",
        help="关闭 20B N-gram/Engram 词表 CPU offload（单卡 40GB 不建议关闭）。",
    )
    start_parser.add_argument(
        "--disable-eager",
        action="store_true",
        help="关闭 --enforce-eager，允许捕获 CUDA Graph（会增加额外显存占用）。",
    )
    start_parser.add_argument(
        "--kv-cache-dtype",
        choices=("auto", "fp8"),
        default=DEFAULT_KV_CACHE_DTYPE,
        help=f"KV Cache 数据类型（A100 SM80 默认 {DEFAULT_KV_CACHE_DTYPE}）。",
    )
    start_parser.add_argument(
        "--enable-mtp",
        action="store_true",
        help="启用 Multi-Token Prediction 投机解码（会增加显存占用，默认关闭）。",
    )
    start_parser.add_argument(
        "--disable-prefix-caching",
        action="store_true",
        help="关闭前缀缓存。",
    )
    start_parser.add_argument(
        "--copy-to-local",
        action="store_true",
        help="启动前将 Drive 模型同步至 /content/models 临时盘以加快加载速度。",
    )
    start_parser.add_argument(
        "--startup-timeout-seconds",
        type=int,
        default=DEFAULT_STARTUP_TIMEOUT_SECONDS,
        help=f"等待服务就绪超时秒数（默认 {DEFAULT_STARTUP_TIMEOUT_SECONDS}）。",
    )
    start_parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="透传给 vllm serve 的额外参数（可重复多次，例如 --extra-arg=--swap-space --extra-arg=4）。",
    )
    start_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅校验参数并打印最终 vllm serve 命令，不校验 Drive/GPU 也不启动进程。",
    )

    subparsers.add_parser("status", help="查看当前项目托管的 vLLM 服务状态。")
    subparsers.add_parser("stop", help="停止当前项目托管的 vLLM 服务。")
    return parser


def main() -> None:
    """解析命令并执行 vLLM 服务的启动、状态查询或停止操作."""
    args = build_arg_parser().parse_args()
    workspace = ColabWorkspace(workspace_dir=args.workspace_dir)
    paths = Qwen4Paths.from_workspace_dir(
        workspace_dir=args.workspace_dir,
        model_dir_name=args.model_dir_name,
    )
    service = VllmService(workspace=workspace, paths=paths)

    match args.action:
        case "start":
            config = VllmServeConfig(
                served_model_name=args.served_model_name,
                host=args.host,
                port=args.port,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                gpu_memory_utilization=args.gpu_memory_utilization,
                cpu_offload_gb=args.cpu_offload_gb,
                engram_cpu_offload=not args.disable_engram_cpu_offload,
                enforce_eager=not args.disable_eager,
                kv_cache_dtype=args.kv_cache_dtype,
                enable_mtp=args.enable_mtp,
                enable_prefix_caching=not args.disable_prefix_caching,
                copy_to_local=args.copy_to_local,
                startup_timeout_seconds=args.startup_timeout_seconds,
            )
            if args.dry_run:
                target_path = (
                    paths.local_model_dir if config.copy_to_local else paths.model_dir
                )
                command = service.build_serve_command(
                    model_path=target_path,
                    config=config,
                    extra_args=args.extra_arg,
                )
                print("Dry-run 启动命令：")
                print(shlex.join(command))
                return

            state = service.start(config=config, extra_args=args.extra_arg)
            print("vLLM 服务已就绪：")
            print(f"  PID：{state.pid}")
            print(f"  接口地址：{state.base_url}/v1")
            print(f"  模型名称：{state.served_model_name}")
            print(f"  模型路径：{state.model_path}")
            print(f"  日志文件：{state.log_file}")

        case "status":
            state = service.load_running_state()
            if state is None:
                print("当前没有由本项目托管的运行中 vLLM 服务。")
                return
            http_ready = service.is_http_ready(state.base_url, state.served_model_name)
            print("检测到托管中的 vLLM 服务：")
            print(f"  PID：{state.pid}")
            print(f"  接口地址：{state.base_url}/v1")
            print(f"  模型名称：{state.served_model_name}")
            print(f"  HTTP 就绪：{'是' if http_ready else '否（可能仍在加载权重）'}")
            print(f"  日志文件：{state.log_file}")

        case "stop":
            stopped = service.stop()
            if stopped:
                print("已停止本项目托管的 vLLM 服务。")
                print(
                    "提醒：停止进程不等于释放 Colab GPU 分配，结束使用后请手动断开/删除 GPU 运行时或切回 CPU。"
                )
            else:
                print("未发现运行中的本项目 vLLM 服务。")


if __name__ == "__main__":
    main()
