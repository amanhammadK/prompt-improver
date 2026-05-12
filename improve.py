#!/usr/bin/env python3
"""
prompt-improver: Turn a weak prompt into an LLM-optimized masterpiece.
"""
import argparse
import os
import sys
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    sys.exit("❌ Missing 'openai' package. Install it with: pip install openai")

SYSTEM_PROMPT = (
    "You are a master prompt engineer. Rewrite the user's prompt to be clearer, more structured, "
    "and more effective for a large language model. Return only the improved prompt, "
    "with no extra commentary, no markdown fences, and no leading/trailing whitespace."
)

CACHE_FILE = Path.home() / ".prompt_improver_last.txt"


def main():
    parser = argparse.ArgumentParser(
        description="Upgrade your prompts from meh to whoa."
    )
    parser.add_argument(
        "prompt", nargs="*", default=None,
        help="The prompt to improve (if not piped via stdin)."
    )
    parser.add_argument(
        "--model", default="gpt-3.5-turbo",
        help="OpenAI model to use (default: gpt-3.5-turbo)."
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show original prompt alongside the improved one."
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save the improved prompt to the cache file (~/.prompt_improver_last.txt)."
    )
    args = parser.parse_args()

    # Collect prompt from stdin or arguments
    if not sys.stdin.isatty():
        # Piped input
        user_prompt = sys.stdin.read().strip()
    elif args.prompt:
        user_prompt = " ".join(args.prompt).strip()
    else:
        parser.error("No prompt provided. Pipe one in or pass it as an argument.")

    if not user_prompt:
        sys.exit("❌ Prompt is empty.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit(
            "❌ OPENAI_API_KEY environment variable not set.\n"
            "   Get your key at https://platform.openai.com/api-keys and set it with:\n"
            "   export OPENAI_API_KEY='sk-...'\n"
        )

    client = OpenAI(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=args.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=1024,
        )
        improved = response.choices[0].message.content.strip()
    except Exception as e:
        sys.exit(f"❌ API error: {e}")

    if args.save:
        CACHE_FILE.write_text(improved)
        print(f"💾 Saved improved prompt to {CACHE_FILE}", file=sys.stderr)

    if args.verbose:
        print("━" * 50)
        print("📝 ORIGINAL:")
        print(user_prompt)
        print("━" * 50)
        print("✨ IMPROVED:")
        print(improved)
        print("━" * 50)
    else:
        print(improved)


if __name__ == "__main__":
    main()
