# Document Summarization Pipeline on AWS (Prototype)

This repository contains a simple prototype for the GenAI on AWS Document Summarization Pipeline assessment. [architecture.md](architecture.md) designs a serverless flow—**Amazon S3**, **AWS Lambda**, **AWS Step Functions** (triggered via **Amazon EventBridge**), and **Amazon Bedrock** (`global.anthropic.claude-haiku-5-5`)—while [prompt_builder.py](prompt_builder.py) implements Option B (dynamic length-based prompts, chunking over 5,000 tokens with 200-token overlap, prompt-injection guards, chunk summary combining, exponential backoff retries, mock mode, and an opt-in `--live` Bedrock Converse mode), and [critical_thinking.txt](critical_thinking.txt) answers Part 3.

**Nothing is deployed and `--live` mode is untested:** all checks so far ran locally with mocked model calls (`17/17` self-tests passing and mock runs on [sample.txt](sample.txt)), using only the Python standard library and storing no keys or account numbers. During AWS CLI checks in `ap-south-1`, Amazon Bedrock returned `"Operation not allowed"` (for both Claude Haiku 5.5 and Amazon Nova Micro) and S3 returned `"NotSignedUp"`; an AWS support case is open to resolve account activation. Note that `BEDROCK_REGION` in `prompt_builder.py` is currently set to `us-east-1` while the CLI checks ran in `ap-south-1`.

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
