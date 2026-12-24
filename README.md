# Document Summarization Pipeline on AWS (Prototype)

This repository is my prototype for the GenAI on AWS Document Summarization Pipeline assessment. In [architecture.md](architecture.md), I outline a serverless design using **Amazon S3**, **AWS Lambda**, **AWS Step Functions** (triggered via **Amazon EventBridge**), and **Amazon Bedrock** (`global.anthropic.claude-haiku-5-5`). For Part 2 (Option B), I wrote [prompt_builder.py](prompt_builder.py) with dynamic length-based prompts, chunking over 5,000 tokens (200-token overlap) with multi-round summary merging, prompt-injection guards, exponential backoff retries, mock mode, and an opt-in `--live` Bedrock Converse mode; [critical_thinking.txt](critical_thinking.txt) covers Part 3.

**Nothing is deployed and `--live` mode is untested.** I ran all checks locally using mocked model calls (`17/17` self-tests passing and mock runs on [sample.txt](sample.txt)), relying only on the Python standard library and keeping keys and account numbers out of the repo. My key assumptions are plain-text UTF-8 input and a rough `~4 characters per token` estimate; during manual AWS CLI checks in `ap-south-1`, Bedrock returned `"Operation not allowed"` (for both Claude Haiku 5.5 and Amazon Nova Micro) and S3 returned `"NotSignedUp"`, so I opened an AWS support case for account activation. Note that `BEDROCK_REGION` in `prompt_builder.py` is set to `us-east-1`, while my CLI checks ran in `ap-south-1`.

## How to Run

No installs or AWS credentials are needed for tests or mock mode:

```bash
# Run the 17 built-in self-test checks
python3 prompt_builder.py --test

# Summarize sample.txt locally using the mocked model (default, $0 cost)
python3 prompt_builder.py sample.txt

# Demo exponential backoff retries locally in mock mode
python3 prompt_builder.py sample.txt --simulate-retries 2

# Optional live Bedrock Converse call (untested; requires boto3, AWS login,
# active Bedrock/account access, and incurs AWS usage charges)
python3 prompt_builder.py sample.txt --live
```
