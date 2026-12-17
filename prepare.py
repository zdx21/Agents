import sys
from pathlib import Path

from huggingface_hub import snapshot_download

for size in sys.argv[1:] or ["1.5"]:
    if size not in ("1.5", "3", "7"):
        raise ValueError(size)
    snapshot_download(
        f"Qwen/Qwen2.5-Coder-{size}B-Instruct",
        cache_dir=Path(__file__).parent / ".cache",
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )
