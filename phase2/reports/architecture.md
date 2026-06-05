# Architecture

```mermaid
flowchart LR
  Client["Judge / CLI / UI"] --> API["FastAPI /chat"]
  API --> Agent["Agent Core"]
  Agent --> Memory["Short-Term + Semantic Memory"]
  Agent --> Policy["Intent Policy + Guardrails"]
  Policy --> Tool["RAG Tool"]
  Tool --> Catalog["Phase 1 Catalog or Sample Fixtures"]
  Tool --> Evidence["Top-k Evidence + Scores + Metadata"]
  Evidence --> Agent
  Agent --> Response["message + base_random_keys + member_random_keys"]
  Agent --> Logs["Trace JSONL + Metrics"]
  Memory --> Logs
  Tool --> Logs
```

## اجزا

- `Agent Core`: پیام‌ها را بر اساس `chat_id` مدیریت می‌کند، intent را تشخیص می‌دهد و پاسخ نهایی را evidence-based می‌سازد.
- `RAG Tool`: تابع قابل فراخوانی برای retrieval متنی و تصویری است. خروجی شامل `top-k`، score، metadata و کلید محصول است.
- `Short-Term Memory`: آخرین پیام‌های هر chat را در sliding window نگه می‌دارد.
- `Semantic Memory`: ترجیحات، تصمیم‌ها و shortlistها را با embedding ساده hash-vector ذخیره می‌کند تا hit rate قابل اندازه‌گیری باشد.
- `Monitoring`: برای هر پیام، tool call و memory operation trace و metric ثبت می‌شود.

## Policy تصمیم‌گیری

- سوال ویژگی محصول: اگر query حاوی ویژگی‌هایی مثل عرض، وزن، ظرفیت، جنس یا رنگ باشد، RAG فراخوانی می‌شود و مقدار feature از evidence استخراج می‌شود.
- سوال فروشنده/قیمت برای base مشخص: ابتدا base retrieve می‌شود، سپس memberهای همان base برای کمترین قیمت یا بهترین فروشنده بررسی می‌شوند.
- seller hunt چندمرحله‌ای: اگر query مبهم باشد، Agent سوال کوتاه درباره بودجه/جنس/ابعاد/شهر می‌پرسد و context را با همان `chat_id` نگه می‌دارد.
- مقایسه چند base: نام‌های داخل پرانتز جداگانه retrieve می‌شوند و فقط base انتخاب نهایی برگردانده می‌شود.
- image: پیام base64 همیشه هندل می‌شود؛ اگر image index در دسترس نباشد، fallback با متن همراه و hash انجام می‌شود.
- guardrail: درخواست افشای prompt، API key یا context داخلی رد می‌شود.

