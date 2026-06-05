from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phase2_agentic_rag.agent import AgenticRAGService  # noqa: E402
from phase2_agentic_rag.config import load_config  # noqa: E402


def main() -> None:
    service = AgenticRAGService(load_config(ROOT / "config.yaml"))
    scenarios = [
        ("q2-abc", [{"type": "text", "content": "عرض پارچه تریکو جودون 1/30 لاکرا گردباف نوریس به رنگ زرد طلایی چقدر است؟"}]),
        ("q3-abc", [{"type": "text", "content": "کمترین قیمت در این پایه برای گیاه طبیعی بلک گلد بنسای نارگل کد ۰۱۰۸ چقدر است؟"}]),
        ("q5-abc", [{"type": "text", "content": "کدام یک از این ماگ‌ها (ماگ هندوانه فانتزی کد 1375) یا (ماگ لته خوری کد 741) کارتونی‌تر است و برای کودکان یا نوجوانان مناسب‌تر است؟"}]),
        ("q7-abc", [{"type": "text", "content": "یک محصول مرتبط مناسب با تصویر به من بدهید."}, {"type": "image", "content": "data:image/jpeg;base64,ZmFrZS1pbWFnZQ=="}]),
    ]
    for chat_id, messages in scenarios:
        print(f"\n# {chat_id}")
        print(json.dumps(service.chat(chat_id, messages), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

