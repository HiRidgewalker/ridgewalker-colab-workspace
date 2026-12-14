"""将同一提交的模型文件逐个下载到 Google Drive。"""

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

REPO_ID = "cyankiwi/Qwen3.8-27B-AWQ-INT4"
PUBLISHER, MODEL = REPO_ID.split("/", 1)
DRIVE = Path("/content/drive")
WORKSPACE = DRIVE / "MyDrive/ridgewalker-colab-workspace"
MODEL_DIR = WORKSPACE / "models" / MODEL / PUBLISHER
LOG_FILE = WORKSPACE / "logs" / MODEL / "download.log"
WEIGHT_INDEX = "model.safetensors.index.json"
SHARDS = {f"model-{index:05d}-of-00005.safetensors" for index in range(1, 6)}
REQUIRED_FILES = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    WEIGHT_INDEX,
    *SHARDS,
}


class DownloadFormatter(logging.Formatter):
    """在终端和文件中隐藏令牌及可能带签名的链接。"""

    _sensitive = re.compile(
        r"https?://[^\s'\"<>]+|\bBearer\s+\S+|\bhf_[a-z0-9]{10,}\b"
        r"|\b(?:access_token|token|signature|x-amz-signature)=[^&\s]+",
        re.IGNORECASE,
    )

    def format(self, record: logging.LogRecord) -> str:
        """在异常链也已展开后统一脱敏。"""
        return self._sensitive.sub("[已隐藏]", super().format(record))


class DownloadProgress(tqdm):
    """保留动态进度条，并将传输中的进度定期写入日志。"""

    def __init__(self, **kwargs: Any) -> None:
        kwargs["disable"] = False
        super().__init__(**kwargs)
        self._started = time.monotonic()
        self._last_log = self._started

    def update(self, n: int | float = 1) -> bool | None:
        """按进度回调累计字节，每十秒记录一次平均速度和可用的剩余时间。"""
        refreshed = super().update(n)
        now = time.monotonic()
        if now - self._last_log < 10:
            return refreshed

        self._last_log = now
        speed = (self.n - self.initial) / (now - self._started)
        remaining = ""
        # Xet 网络字节数受压缩和去重影响，只有文件重建的总大小可信。
        if self.total and speed > 0 and not self.desc.endswith(": downloading bytes"):
            seconds = max(0, self.total - self.n) / speed
            remaining = f" | 总计 {self.total} B | 预计剩余 {seconds:.0f} 秒"
        logging.info(
            "进度 %s | 已处理 %d B | %.2f MiB/s%s",
            self.desc,
            self.n,
            speed / 1024**2,
            remaining,
        )
        return refreshed


class HuggingFaceModel:
    """读取仓库清单，并按指定提交获取单个文件。"""

    def __init__(self, repo_id: str) -> None:
        self._repo_id = repo_id
        self._api = HfApi()

    def list_files(self) -> tuple[str, dict[str, int]]:
        """获取提交哈希以及各文件的预期字节数。"""
        info = self._api.model_info(self._repo_id, files_metadata=True)
        if not info.sha or not info.siblings:
            raise ValueError(f"仓库缺少提交版本或文件清单 repo_id={self._repo_id}")
        files = {}
        for entry in info.siblings:
            if entry.size is None:
                raise ValueError(f"文件大小未知 filename={entry.rfilename}")
            files[entry.rfilename] = entry.size
        return info.sha, files

    def download_file(self, filename: str, revision: str, target: Path) -> Path:
        """将单个文件下载到指定目录，保留 Hugging Face 的复用机制。"""
        path = hf_hub_download(
            repo_id=self._repo_id,
            filename=filename,
            revision=revision,
            local_dir=target,
            tqdm_class=DownloadProgress,
        )
        return Path(path)


def main() -> int:
    """检查挂载，逐文件下载并记录结果，失败时返回非零状态。"""
    started = time.monotonic()
    my_drive = DRIVE / "MyDrive"
    if (
        not DRIVE.is_mount()
        or not my_drive.is_dir()
        or not os.access(my_drive, os.R_OK | os.W_OK | os.X_OK)
    ):
        logging.error("无法访问 Google Drive，请先在本机执行 colab drivemount -s colab-session")
        return 1

    formatter = DownloadFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO, handlers=[console], force=True)
    logging.captureWarnings(True)
    hub = logging.getLogger("huggingface_hub")
    hub.handlers.clear()
    hub.propagate = True
    hub.setLevel(logging.INFO)

    stage = "准备日志目录"
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        log = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
        log.setFormatter(formatter)
        logging.getLogger().addHandler(log)
        logging.info("开始下载 | 仓库 %s | 目标 %s | 日志 %s", REPO_ID, MODEL_DIR, LOG_FILE)
        stage = "获取文件清单"
        model = HuggingFaceModel(REPO_ID)
        revision, files = model.list_files()
        logging.info("提交 %s | 共 %d 个文件 | %d B", revision, len(files), sum(files.values()))
        missing = REQUIRED_FILES - files.keys()
        if missing:
            raise ValueError(f"提交缺少模型文件 revision={revision}, missing={sorted(missing)}")
        # 先核对索引，避免下载全部权重后才发现分片不匹配。
        filenames = [WEIGHT_INDEX] + sorted(files.keys() - {WEIGHT_INDEX})
        with logging_redirect_tqdm():
            for index, filename in enumerate(filenames, start=1):
                size = files[filename]
                stage = f"[{index}/{len(files)}] {filename}"
                file_started = time.monotonic()
                logging.info("%s 开始 | %d B", stage, size)
                path = model.download_file(filename, revision, MODEL_DIR)
                actual = path.stat().st_size
                if actual != size:
                    raise OSError(
                        f"文件大小不符 filename={filename}, expected={size}, actual={actual}"
                    )
                if filename == WEIGHT_INDEX:
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                    shards = set(manifest["weight_map"].values())
                    if shards != SHARDS:
                        raise ValueError(f"索引中的权重分片与预期不符 shards={sorted(shards)}")
                    logging.info("权重索引已核对 | 共 %d 个分片", len(shards))
                elapsed = time.monotonic() - file_started
                logging.info("%s 完成 | %d B | %.1f 秒", stage, actual, elapsed)
    except (Exception, KeyboardInterrupt) as exc:
        logging.exception("下载失败 | %s | 已用 %.1f 秒", stage, time.monotonic() - started)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1

    logging.info("下载完成 | 共 %d 个文件 | 总耗时 %.1f 秒", len(files), time.monotonic() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
