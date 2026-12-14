"""Colab 工作区初始化脚本，用于校验 Google Drive 挂载并创建持久化目录."""

from dataclasses import dataclass
import importlib
import importlib.util
import os
from pathlib import Path

DRIVE_MOUNT_PATH = Path("/content/drive")
MY_DRIVE_DIR = DRIVE_MOUNT_PATH / "MyDrive"
WORKSPACE_DIR_NAME = "ridgewalker-colab-workspace"
WORKSPACE_DIR = MY_DRIVE_DIR / WORKSPACE_DIR_NAME


class WorkspaceSetupException(Exception):
    """Google Drive 挂载或工作区持久化目录初始化失败时抛出."""


@dataclass(slots=True, frozen=True)
class WorkspacePaths:
    """Google Drive 中的持久化工作区路径集合."""

    workspace_dir: Path
    models_dir: Path
    data_dir: Path
    outputs_dir: Path
    uv_cache_dir: Path

    @classmethod
    def from_workspace_dir(cls, workspace_dir: Path) -> "WorkspacePaths":
        """基于工作区根目录构建各持久化子目录路径."""
        return cls(
            workspace_dir=workspace_dir,
            models_dir=workspace_dir / "models",
            data_dir=workspace_dir / "data",
            outputs_dir=workspace_dir / "outputs",
            uv_cache_dir=workspace_dir / ".cache" / "uv",
        )

    def all_directories(self) -> tuple[Path, ...]:
        """返回需要初始化的全部目录."""
        return (
            self.workspace_dir,
            self.models_dir,
            self.data_dir,
            self.outputs_dir,
            self.uv_cache_dir,
        )


class ColabWorkspace:
    """管理 Google Drive 挂载校验与持久化目录初始化."""

    def __init__(
        self,
        drive_mount_path: Path = DRIVE_MOUNT_PATH,
        my_drive_dir: Path = MY_DRIVE_DIR,
        workspace_dir: Path = WORKSPACE_DIR,
    ) -> None:
        """初始化工作区路径配置."""
        self.drive_mount_path = drive_mount_path
        self.my_drive_dir = my_drive_dir
        self.paths = WorkspacePaths.from_workspace_dir(workspace_dir)

    def is_drive_ready(self) -> bool:
        """检查 Google Drive 是否已真实挂载且 MyDrive 可访问."""
        return os.path.ismount(self.drive_mount_path) and self.my_drive_dir.is_dir()

    def ensure_drive_mounted(self) -> None:
        """确认 Google Drive 已挂载；未挂载且处于 Colab 内核时尝试触发挂载.

        Raises:
            WorkspaceSetupException: 非 Colab 运行时、挂载失败或挂载后仍无法访问 MyDrive 时抛出.
        """
        if self.is_drive_ready():
            return

        if (
            importlib.util.find_spec("google") is None
            or importlib.util.find_spec("google.colab") is None
        ):
            raise WorkspaceSetupException(
                "未检测到 Colab 运行时环境，无法自动挂载 Google Drive: "
                f"mount_path={self.drive_mount_path}"
            )

        try:
            drive_module = importlib.import_module("google.colab.drive")
            drive_module.mount(str(self.drive_mount_path))
        except Exception as exc:
            raise WorkspaceSetupException(
                "Google Drive 挂载失败，请先在 Colab 网页端或同一运行时内完成挂载后重试: "
                f"mount_path={self.drive_mount_path}"
            ) from exc

        if not self.is_drive_ready():
            raise WorkspaceSetupException(
                "未检测到有效的 Drive 挂载或 MyDrive 目录，已停止初始化: "
                f"mount_path={self.drive_mount_path}, my_drive_dir={self.my_drive_dir}"
            )

    def initialize_directories(self) -> WorkspacePaths:
        """在确认 Drive 就绪后幂等创建工作区持久化目录.

        Raises:
            WorkspaceSetupException: Drive 未就绪时抛出，禁止回退到同名本地目录.
        """
        if not self.is_drive_ready():
            raise WorkspaceSetupException(
                "Google Drive 尚未就绪，拒绝创建工作区目录: "
                f"mount_path={self.drive_mount_path}, my_drive_dir={self.my_drive_dir}"
            )

        for directory in self.paths.all_directories():
            directory.mkdir(parents=True, exist_ok=True)

        return self.paths


def main() -> None:
    """校验 Google Drive 挂载并初始化持久化工作区目录."""
    workspace = ColabWorkspace()
    workspace.ensure_drive_mounted()
    paths = workspace.initialize_directories()

    print(f"Google Drive 已就绪：{workspace.my_drive_dir}")
    print(f"持久化工作区已就绪：{paths.workspace_dir}")
    print(f"  MODELS_DIR   -> {paths.models_dir}")
    print(f"  DATA_DIR     -> {paths.data_dir}")
    print(f"  OUTPUTS_DIR  -> {paths.outputs_dir}")
    print(f"  UV_CACHE_DIR -> {paths.uv_cache_dir}")


if __name__ == "__main__":
    main()
