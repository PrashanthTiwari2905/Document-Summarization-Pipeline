# Part 1: Document Summarization Pipeline — Architecture Design

> **Status:** **Design only — not deployed to AWS.** Local code exists only in [prompt_builder.py](prompt_builder.py) (tested in mock mode; `--live` is untested because manual Bedrock CLI checks for `global.anthropic.claude-haiku-5-5` and `apac.amazon.nova-micro-v1:0` in `ap-south-1` both returned `"Operation not allowed"`).

This design prioritizes simplicity, low operational overhead, and pay-per-use pricing over production complexity. Every core component is serverless, so there are no servers or GPUs to manage.

---

## 1. AWS Service Selection (All Design Only — Not Deployed)

### Storage: Amazon S3
Amazon S3 stores both the uploaded source documents (under an `uploads/` prefix) and the generated summaries (under a `summaries/` prefix). It is highly durable, inexpensive, and handles any file size without needing to manage disks or databases. S3 also natively emits upload events that automatically kick off the pipeline, and lifecycle rules can expire old files to keep storage costs low.

### Processing: AWS Lambda
AWS Lambda runs lightweight Python functions to validate incoming files, extract plain text, split oversized documents into chunks, build prompts, and save finished summaries back to S3. Because Lambda is serverless and billed per millisecond of execution, it costs almost nothing at low traffic while scaling automatically during upload spikes. It also pairs directly with IAM roles so each function only gets access to the S3 prefixes and Bedrock models it actually needs.

### AI Model Inference: Amazon Bedrock
Amazon Bedrock provides a managed, serverless API to call foundation models without hosting GPUs or managing model deployments. It keeps document data inside the AWS boundary (encrypted in transit and at rest, and never used to train base models), which matters for private user uploads. It also lets us switch models with a single config change, and optionally attach Bedrock Guardrails later (design only — not configured in `prompt_builder.py`).

### Orchestration: AWS Step Functions (Design Only)
AWS Step Functions coordinates the pipeline end to end: validate the file, check its size, chunk if needed, call Bedrock (in parallel for multiple chunks), combine the results, and write the final summary. Using Step Functions instead of chaining Lambdas together gives us a clear visual workflow, built-in retry and error handling (such as exponential backoff on throttling), and easy debugging per execution. Amazon EventBridge simply acts as the lightweight glue that detects new S3 uploads and starts the Step Functions execution.

*(Supporting design-only notes: **Amazon API Gateway** or a short-lived **S3 pre-signed URL** can handle delivery, **Amazon SNS** can notify users, and **Amazon Textract** would be added for scanned PDFs or images.)*

---

## 2. Data Flow Diagram

```text
+------------------+
|       User       |
| (uploads .txt)   |
+--------+---------+
         |
         | 1. Upload document
         v
+------------------+     2. ObjectCreated     +---------------------+
|    Amazon S3     |------------------------->|  Amazon EventBridge |
|  (uploads/...)   |         event            |  (triggers workflow)|
+------------------+                          +----------+----------+
                                                         |
                                                         | 3. Start execution
                                                         v
+-------------------------------------------------------------------+
|                       AWS Step Functions                          |
|                         (design only)                             |
|                                                                   |
|  [A] Lambda: Read & Validate Text                                 |
|       - Skips empty/whitespace files                              |
|       - Rejects oversized files (> 100,000 estimated tokens)      |
|       - Counts chars & estimates tokens (~4 chars/token)          |
|                        |                                          |
|                        v                                          |
|  [B] Choice: Longer than 5,000 tokens?                            |
|       |                           |                               |
|       | No (<= 5,000 tokens)      | Yes (5,001-100,000 tokens)    |
|       v                           v                               |
|  [C1] Single-pass prompt     [C2] Split into 5,000-token chunks   |
|       (tiny / short / medium)     (200-token overlap)             |
|       |                           |                               |
|       |                           v                               |
|       |                      [C3] Map State (design only: parallel|
|       |                           in Step Functions; sequential   |
|       |                           loop in prompt_builder.py)      |
|       |                           -> summarize each chunk         |
|       |                           |                               |
|       |                           v                               |
|       |                      [C4] Combine prompt (reduce step)    |
|       +------------+--------------+                               |
|                    |                                              |
|                    v                                              |
|  [D] Bedrock Converse (global.anthropic.claude-haiku-5-5)         |
|       - maxTokens: 4000 (headroom for adaptive thinking)          |
|       - Fails unless stopReason == "end_turn"; text blocks only   |
|       - Retries transient errors: max 3 retries (1s, 2s, 4s)      |
|       - Fails fast on permanent errors (1 attempt)                |
|                    |                                              |
|                    v                                              |
|  [E] Lambda: Save Summary & Metadata (design only)                |
+------------------------------------+------------------------------+
                                     |
                                     | 4. Write summary (.txt/.json)
                                     v
                           +------------------+
                           |    Amazon S3     |
                           | (summaries/...)  |
                           +--------+---------+
                                    |
                                    | 5. Deliver summary (pre-signed URL
                                    |    or notification via SNS/email)
                                    v
                           +------------------+
                           |       User       |
                           +------------------+
```

On unrecoverable errors (e.g., oversized file or exhausted retries), Step Functions catches the failure, logs the details to **Amazon CloudWatch** (design only), and notifies the caller rather than failing silently.

---

## 3. GenAI Model Selection

**Selected Model:** **Claude Haiku 5.5** on Amazon Bedrock — `prompt_builder.py` sets `BEDROCK_MODEL_ID = "global.anthropic.claude-haiku-5-5"` and `BEDROCK_REGION = "us-east-1"` (note: manual CLI checks in `ap-south-1` returned `"Operation not allowed"`, so `--live` mode is untested).

Why it fits document summarization well:
- **Fast and cost-efficient:** Haiku 5.5 is Anthropic's fastest, lowest-cost model in the Claude 5.5 family, built for high-volume, cost-sensitive automation—ideal when summarizing many user uploads or multiple chunks per document.
- **Strong instruction following and quality:** It reliably follows formatting constraints (bullet counts, length limits, objective tone) without unnecessary filler, and supports **effort controls** (design only — not set in `prompt_builder.py`) so effort can be kept low for simple summaries and dialed up only when needed.
- **Massive context window & native AWS controls:** With a **1M-token context window** and up to **128K output tokens**, it handles very long documents and combined chunk summaries comfortably. Running it on Bedrock also keeps data inside AWS with encryption, IAM access control, and optional **Bedrock Guardrails** (design only — not configured).
- **Easy upgrade path:** If a niche workload ever needs deeper analysis (e.g., dense legal or financial contracts), switching to a larger Claude tier on Bedrock is a one-line model ID change.

---

## 4. Cost and Performance Trade-offs

### Trade-off 1: Asynchronous Event-Driven Processing vs. Real-Time Synchronous API
- **Options:** Return the summary immediately while the user waits on an HTTP request (synchronous), or trigger a background workflow via S3 + Step Functions (design only) and deliver the result when ready (asynchronous).
- **Decision:** **Asynchronous processing.**
- **Why:** Summarizing long documents can take several seconds to over a minute, which risks API Gateway's default 29-second timeout and a poor user experience. An event-driven async pipeline handles spikes smoothly, lets us retry transient Bedrock throttling without failing the user's request, and avoids paying for idle waiting time.

### Trade-off 2: Smaller/Faster Model (Claude Haiku 5.5) vs. Larger/More Capable Model (Sonnet / Opus)
- **Options:** Default to a fast, inexpensive model like Haiku 5.5, or use a larger, higher-cost model like Sonnet or Opus for maximum reasoning depth.
- **Decision:** **Claude Haiku 5.5 as the default model.**
- **Why:** General document summarization is a well-defined compression and extraction task that rarely requires frontier reasoning. Using Haiku 5.5 keeps token costs low and turnaround fast for the majority of uploads, while its effort controls (design only) and Bedrock's easy model switching let us handle harder documents only when necessary.

### Trade-off 3: Chunking Large Documents vs. Single-Pass Full-Document Call
- **Options:** Send an entire long document in one Bedrock prompt (simpler code, leverages Haiku 5.5's 1M-token context window), or split documents over 5,000 tokens into chunks and summarize them in a map-reduce flow.
- **Decision:** **Single pass up to 5,000 tokens; chunk 5,001–100,000 tokens into 5,000-token chunks (200-token overlap); reject over 100,000 tokens.**
- **Why:** A single pass is simpler and cheaper for short documents because there is no extra "combine" call. Once a document exceeds 5,000 tokens, chunking keeps each Bedrock call smaller, easier to retry (`max_retries=3` with 1s, 2s, 4s backoff on transient errors only; parallel in Step Functions [design only], sequential in `prompt_builder.py`), and reduces the risk of missing details buried in the middle—while rejecting inputs over 100,000 tokens protects against runaway cost and timeouts.
