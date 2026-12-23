# Document Summarization Pipeline on AWS (Prototype)

This repository contains a simple, interview-friendly prototype for the GenAI on AWS Document Summarization Pipeline assessment. In [architecture.md](architecture.md), the proposed system uses a serverless design—**Amazon S3** for storage, **AWS Lambda** for processing, **AWS Step Functions** (triggered via **Amazon EventBridge**) for orchestration, and **Amazon Bedrock** running **Claude Haiku 5.5** (`global.anthropic.claude-haiku-5-5`) for inference—so there are no servers or GPUs to manage and costs stay pay-per-use. For Part 2 (Option B), [prompt_builder.py](prompt_builder.py) implements `build_summarization_prompt()`, `chunk_text()`, `sanitize_and_inspect()`, `build_combine_prompt()`, `call_with_retry()`, `make_mock_model_caller()`, `extract_converse_text()`, `make_bedrock_converse_caller()`, `summarize_document()`, and `run_self_test()` using only the Python standard library in test and mock modes.

This is a **local prototype, not a deployed production app**: the AWS architecture in [architecture.md](architecture.md) is **not deployed**, no AWS resources were created, and no account numbers, passwords, or keys are stored in this repository. All model calls in my tests were **mocked locally** (`--test` passed 17/17 checks, and mock mode ran cleanly on [sample.txt](sample.txt)). Manual AWS CLI `converse` checks against **Claude Haiku 5.5** (`global.anthropic.claude-haiku-5-5`) and **Amazon Nova Micro** (`apac.amazon.nova-micro-v1:0`) on Bedrock in `ap-south-1` both returned `"Operation not allowed"` (`ValidationException`), likely due to an account-level Bedrock restriction; as a result, **`--live` mode is untested** (note that `BEDROCK_REGION` in `prompt_builder.py` is currently set to `us-east-1`, while the manual CLI checks used `ap-south-1`).

## Files

- `architecture.md` — Part 1: proposed AWS service choices, ASCII data flow diagram, model selection (`global.anthropic.claude-haiku-5-5`), and 3 cost/performance trade-offs.
- `prompt_builder.py` — Part 2 (Option B): dynamic prompt builder, chunking over 5,000 tokens with overlap, prompt-injection sanitization and warnings, chunk summary combining, exponential backoff retries, mock mode, opt-in `--live` Bedrock Converse mode, and built-in self-tests.
- `critical_thinking.txt` — Part 3: brief answers (4 sentences each) on hallucination risk, prompt injection, and reducing a $500/month bill.
- `sample.txt` — example cloud migration report (~468 estimated tokens) used to test mock mode.

## How to Run

No installs or AWS credentials are needed for self-tests or mock mode:

```bash
# Run the 17 built-in self-test checks (run_self_test)
python3 prompt_builder.py --test

# Summarize sample.txt locally using the mocked model (default, $0 cost)
python3 prompt_builder.py sample.txt

# Demo exponential backoff retries locally in mock mode
python3 prompt_builder.py sample.txt --simulate-retries 2
```

### Optional Live Mode (Untested)

Calls `make_bedrock_converse_caller()` using `boto3` Amazon Bedrock **Converse** (`BEDROCK_MODEL_ID = "global.anthropic.claude-haiku-5-5"`, `BEDROCK_REGION = "us-east-1"`). Requires `boto3`, working AWS credentials via your local AWS login/IAM setup (never hardcoded), and enabled Bedrock model access on your account, and **incurs AWS usage charges**:

```bash
python3 prompt_builder.py sample.txt --live
```
