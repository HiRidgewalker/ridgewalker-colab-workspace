"""Qwen4-35B-A3B-FP8 纯 CPU 阶段模型下载、完整性校验与准备清单落盘脚本."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

from setup_workspace import ColabWorkspace, WORKSPACE_DIR
from src.qwen4_fp8.config import (
    DEFAULT_MODEL_DIR_NAME,
    DEFAULT_MODEL_REPO_ID,
    MIN_REQUIRED_DISK_GB,
    ModelNotPreparedException,
    PrepareManifest,
    Qwen4Paths,
    Qwen4WorkflowException,
    REQUIRED_MODEL_CONFIG_FILE,
    SAFETENSORS_INDEX_FILE,
    TOKENIZER_CANDIDATE_FILES,
)

BYTES_PER_GIB = 1024**3


@dataclass(slots=True, frozen=True)
class ModelVerificationResult:
    """本地模型目录完整性校验结果."""

    safetensors_count: int
    total_size_bytes: int


class ModelPreparer:
    """编排纯 CPU 阶段的 Drive 校验、hf CLI 模型下载与本地完整性检查."""

    def __init__(
        self,
        workspace: ColabWorkspace,
        paths: Qwen4Paths,
        repo_id: str = DEFAULT_MODEL_REPO_ID,
    ) -> None:
        """初始化模型准备器."""
        self.workspace = workspace
        self.paths = paths
        self.repo_id = repo_id

    def prepare_workspace(self) -> None:
        """校验 Google Drive 真实挂载并初始化持久化目录."""
        self.workspace.ensure_drive_mounted()
        self.workspace.initialize_directories()
        self.paths.output_dir.mkdir(parents=True, exist_ok=True)

    def check_disk_space(self, min_required_gb: float = MIN_REQUIRED_DISK_GB) -> float:
        """检查 Drive 模型目录所在卷的剩余空间（单位 GiB）.

        Raises:
            Qwen4WorkflowException: 剩余空间低于阈值时抛出.
        """
        target_dir = self.paths.workspace_paths.models_dir
        usage = shutil.disk_usage(target_dir)
        free_gb = usage.free / BYTES_PER_GIB
        if free_gb < min_required_gb:
            raise Qwen4WorkflowException(
                "Google Drive 剩余空间不足，无法安全存放 FP8 权重: "
                f"models_dir={target_dir}, free_gb={free_gb:.2f}, required_gb={min_required_gb:.2f}"
            )
        return free_gb

    def download_model(self, revision: str | None = None) -> None:
        """调用官方 hf download CLI 将模型下载到 Drive 持久化目录.

        Raises:
            Qwen4WorkflowException: 未安装 hf CLI 或下载命令返回非零退出码时抛出.
        """
        hf_binary = self._require_hf_binary()
        self.paths.model_dir.mkdir(parents=True, exist_ok=True)

        command = [
            hf_binary,
            "download",
            self.repo_id,
            "--local-dir",
            str(self.paths.model_dir),
        ]
        if revision is not None:
            command.extend(["--revision", revision])

        child_env = os.environ.copy()
        child_env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

        result = subprocess.run(command, env=child_env, check=False)
        if result.returncode != 0:
            raise Qwen4WorkflowException(
                "hf download 执行失败: "
                f"repo_id={self.repo_id}, model_dir={self.paths.model_dir}, "
                f"returncode={result.returncode}"
            )

    def verify_hf_cache(self, revision: str | None = None) -> bool:
        """调用官方 hf cache verify 校验本地模型目录文件哈希与完整性.

        Raises:
            Qwen4WorkflowException: 未安装 hf CLI 或校验失败时抛出.
        """
        hf_binary = self._require_hf_binary()
        command = [
            hf_binary,
            "cache",
            "verify",
            self.repo_id,
            "--local-dir",
            str(self.paths.model_dir),
            "--fail-on-missing-files",
        ]
        if revision is not None:
            command.extend(["--revision", revision])

        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            raise Qwen4WorkflowException(
                "hf cache verify 校验失败: "
                f"repo_id={self.repo_id}, model_dir={self.paths.model_dir}, "
                f"returncode={result.returncode}"
            )
        return True

    def verify_local_model(self) -> ModelVerificationResult:
        """校验本地模型目录中的配置、分词器与 safetensors 权重分片.

        Raises:
            ModelNotPreparedException: 目录不存在、关键文件缺失或权重分片损坏时抛出.
        """
        model_dir = self.paths.model_dir
        if not model_dir.is_dir():
            raise ModelNotPreparedException(
                f"模型目录不存在，请先在 CPU 运行时下载模型: model_dir={model_dir}"
            )

        config_path = model_dir / REQUIRED_MODEL_CONFIG_FILE
        if not config_path.is_file():
            raise ModelNotPreparedException(
                f"缺少模型配置文件: config_path={config_path}"
            )
        self._validate_json_file(config_path)

        has_tokenizer = any(
            (model_dir / candidate).is_file() for candidate in TOKENIZER_CANDIDATE_FILES
        )
        if not has_tokenizer:
            candidates = ",".join(TOKENIZER_CANDIDATE_FILES)
            raise ModelNotPreparedException(
                f"缺少分词器文件: model_dir={model_dir}, expected_any={candidates}"
            )

        safetensors_files = self._collect_safetensors_files(model_dir)
        if not safetensors_files:
            raise ModelNotPreparedException(
                f"未检测到任何 safetensors 权重文件: model_dir={model_dir}"
            )

        for shard_path in safetensors_files:
            if shard_path.stat().st_size <= 0:
                raise ModelNotPreparedException(
                    f"检测到空权重分片，请重新下载校验: shard_path={shard_path}"
                )

        total_size_bytes = self._calculate_model_size_bytes(model_dir)
        return ModelVerificationResult(
            safetensors_count=len(safetensors_files),
            total_size_bytes=total_size_bytes,
        )

    def write_manifest(
        self,
        verification: ModelVerificationResult,
        hf_cache_verified: bool,
    ) -> PrepareManifest:
        """将校验通过的准备结果写入持久化清单文件."""
        manifest = PrepareManifest(
            repo_id=self.repo_id,
            local_dir=str(self.paths.model_dir),
            safetensors_count=verification.safetensors_count,
            total_size_bytes=verification.total_size_bytes,
            prepared_at_utc=datetime.now(timezone.utc).isoformat(),
            python_version=platform.python_version(),
            hf_cache_verified=hf_cache_verified,
        )
        self.paths.manifest_file.write_text(manifest.to_json() + "\n", encoding="utf-8")
        return manifest

    def _require_hf_binary(self) -> str:
        hf_binary = shutil.which("hf")
        if hf_binary is None:
            raise Qwen4WorkflowException(
                "未找到 hf CLI，请先执行 uv sync --extra cpu 安装依赖: command=hf"
            )
        return hf_binary

    def _validate_json_file(self, json_path: Path) -> None:
        try:
            json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelNotPreparedException(
                f"模型 JSON 文件损坏或不可读: file_path={json_path}"
            ) from exc

    def _collect_safetensors_files(self, model_dir: Path) -> list[Path]:
        index_path = model_dir / SAFETENSORS_INDEX_FILE
        if index_path.is_file():
            return self._collect_indexed_shards(model_dir, index_path)
        return sorted(model_dir.glob("*.safetensors"))

    def _collect_indexed_shards(self, model_dir: Path, index_path: Path) -> list[Path]:
        try:
            index_payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelNotPreparedException(
                f"权重索引文件损坏: index_path={index_path}"
            ) from exc

        weight_map = index_payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ModelNotPreparedException(
                f"权重索引缺少有效 weight_map: index_path={index_path}"
            )

        shard_names = sorted({str(name) for name in weight_map.values()})
        shard_paths: list[Path] = []
        missing_shards: list[str] = []
        for shard_name in shard_names:
            shard_path = model_dir / shard_name
            if not shard_path.is_file():
                missing_shards.append(shard_name)
            else:
                shard_paths.append(shard_path)

        if missing_shards:
            preview = ",".join(missing_shards[:5])
            raise ModelNotPreparedException(
                "权重分片不完整，请在 CPU 运行时继续下载: "
                f"model_dir={model_dir}, missing_count={len(missing_shards)}, "
                f"missing_sample={preview}"
            )

        return shard_paths

    def _calculate_model_size_bytes(self, model_dir: Path) -> int:
        total_bytes = 0
        for file_path in model_dir.rglob("*"):
            if not file_path.is_file():
                continue
            if ".cache" in file_path.relative_to(model_dir).parts:
                continue
            total_bytes += file_path.stat().st_size
        return total_bytes


def parse_args() -> argparse.Namespace:
    """解析 CPU 准备阶段命令行参数."""
    parser = argparse.ArgumentParser(
        description="在 Colab CPU 运行时下载并校验 Qwen/Qwen4-35B-A3B-FP8 模型。"
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=WORKSPACE_DIR,
        help="Google Drive 持久化工作区目录（默认 /content/drive/MyDrive/ridgewalker-colab-workspace）。",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_MODEL_REPO_ID,
        help=f"Hugging Face 模型仓库 ID（默认 {DEFAULT_MODEL_REPO_ID}）。",
    )
    parser.add_argument(
        "--model-dir-name",
        default=DEFAULT_MODEL_DIR_NAME,
        help=f"Drive models/ 下的子目录名（默认 {DEFAULT_MODEL_DIR_NAME}）。",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="可选：指定模型分支或 commit hash。",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="跳过 hf download，仅校验 Drive 中已有模型文件并写入准备清单。",
    )
    parser.add_argument(
        "--skip-hf-verify",
        action="store_true",
        help="跳过联网执行的 hf cache verify 哈希校验（仅做本地结构与分片检查）。",
    )
    parser.add_argument(
        "--skip-space-check",
        action="store_true",
        help="跳过下载前的剩余磁盘空间阈值检查。",
    )
    parser.add_argument(
        "--min-disk-gb",
        type=float,
        default=MIN_REQUIRED_DISK_GB,
        help=f"下载前要求的最低剩余空间 GiB（默认 {MIN_REQUIRED_DISK_GB}）。",
    )
    return parser.parse_args()


def main() -> None:
    """执行纯 CPU 阶段模型准备与完整性校验."""
    args = parse_args()
    workspace = ColabWorkspace(workspace_dir=args.workspace_dir)
    paths = Qwen4Paths.from_workspace_dir(
        workspace_dir=args.workspace_dir,
        model_dir_name=args.model_dir_name,
    )
    preparer = ModelPreparer(workspace=workspace, paths=paths, repo_id=args.repo_id)

    preparer.prepare_workspace()

    if not args.check_only:
        if not args.skip_space_check:
            free_gb = preparer.check_disk_space(min_required_gb=args.min_disk_gb)
            print(f"Drive 剩余空间检查通过：{free_gb:.2f} GiB >= {args.min_disk_gb:.2f} GiB")
        print(f"开始通过 hf download 下载模型：{args.repo_id} -> {paths.model_dir}")
        preparer.download_model(revision=args.revision)

    hf_cache_verified = False
    if not args.skip_hf_verify:
        print(f"开始执行 hf cache verify：{args.repo_id} ({paths.model_dir})")
        hf_cache_verified = preparer.verify_hf_cache(revision=args.revision)

    verification = preparer.verify_local_model()
    manifest = preparer.write_manifest(
        verification=verification,
        hf_cache_verified=hf_cache_verified,
    )
    total_gb = manifest.total_size_bytes / BYTES_PER_GIB

    print("CPU 阶段模型准备完成：")
    print(f"  模型仓库：{manifest.repo_id}")
    print(f"  模型目录：{manifest.local_dir}")
    print(f"  权重分片：{manifest.safetensors_count} 个")
    print(f"  总计体积：{total_gb:.2f} GiB")
    print(f"  状态清单：{paths.manifest_file}")
    print("下一步：请将 Colab 运行时切换为 A100 40GB GPU，并按 src/qwen4_fp8/GPU_RUN.md 启动服务。")


if __name__ == "__main__":
    main()
