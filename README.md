# prompt-improver

> **Upgrade your prompts from 'meh' to 'whoa' in one command.**

![Demo](demo.webp)

A tiny CLI tool that rewrites any LLM prompt to be more structured, clear, and effective using OpenAI's API (GPT-3.5/4). Pipe a weak prompt in, get a masterpiece out.

## Why?
Most prompts are ad‑hoc, verbose, and confuse the model. This tool acts as your personal prompt engineer, refining your words into something that actually gets the result you want.

## Install
```bash
pip install openai
# Then just save improve.py somewhere in your PATH, e.g.:
sudo cp improve.py /usr/local/bin/prompt-improver && sudo chmod +x /usr/local/bin/prompt-improver
```

## Usage
Get your OpenAI API key from https://platform.openai.com/api-keys and:

```bash
export OPENAI_API_KEY="sk-..."
```

Pipe a prompt:
```bash
echo "write a poem about AI" | prompt-improver
```

Pass as argument:
```bash
prompt-improver "explain recursion in plain english"
```

Verbose (see before/after):
```bash
echo "help me code" | prompt-improver --verbose
```

Save the result for later:
```bash
echo "draft a tweet about climate change" | prompt-improver --save
```

Choose a model:
```bash
echo "summarise this article" | prompt-improver --model gpt-4
```

## Example
```bash
$ echo "write about AI taking jobs" | prompt-improver --verbose
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📝 ORIGINAL:
write about AI taking jobs
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✨ IMPROVED:
Write a balanced analysis of how artificial intelligence is reshaping the job market, including both positive and negative impacts on employment. Begin with an introduction to AI adoption trends, then discuss automation of repetitive tasks, creation of new job categories, and the importance of upskilling. End with actionable recommendations for professionals in the tech industry.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## Requirements
- Python 3.7+
- `openai` package (`pip install openai`)
- An OpenAI API key

## Badges
![Python](https://img.shields.io/badge/python-3.7+-blue?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

## License
MIT – do whatever you want.
