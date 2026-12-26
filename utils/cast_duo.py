#!/usr/bin/env python3
# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0
"""Make two Ollama models talk to each other.

Only the standard library is needed, Ollama must be running and the models
already pulled. The two models, which can be the same one, and the opening
message are required:

    python3 utils/cast_duo.py smollm2:135m antoniopelusi/cast 'Hi there!'
    python3 utils/cast_duo.py antoniopelusi/cast antoniopelusi/cast 'Hello!'

The first model answers the opening message.

It is a plain chat: both models run with their default sampling settings, there
is no limit on the replies and it goes on until Ctrl+C. Each model uses its whole
context window, and Ollama drops the oldest messages when it is full. Everything
is also saved to a log file, which is overwritten at every run.
"""

import argparse
import itertools
import json
import sys
import urllib.error
import urllib.request

def history_for(transcript, bot):
    """The conversation as seen by one bot: its lines are "assistant", the rest "user"."""
    messages = [
        {"role": "assistant" if speaker == bot else "user", "content": text}
        for speaker, text in transcript
    ]
    while messages and messages[0]["role"] == "assistant":
        messages.pop(0)
    return messages


def show(text, log):
    """Write to the terminal and to the log at once, so nothing is lost on Ctrl+C."""
    print(text, end="", flush=True)
    print(text, end="", file=log, flush=True)


def post(host, path, body):
    """Send a JSON request to Ollama and return the open response."""
    request = urllib.request.Request(
        f"{host}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        return urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        hint = f"\nTry: ollama pull {body['model']}" if error.code == 404 else ""
        sys.exit(f"\nOllama error {error.code}: {detail}{hint}")
    except urllib.error.URLError as error:
        sys.exit(f"\nCannot reach Ollama at {host} ({error.reason}). Is it running?")


def context_window(host, model):
    """The whole context window supported by a model, or None if not declared."""
    with post(host, "/api/show", {"model": model}) as response:
        info = json.load(response).get("model_info", {})
    return info.get(f"{info.get('general.architecture')}.context_length")


def reply(host, model, context, messages, log):
    """Stream one answer and return it."""
    body = {"model": model, "messages": messages, "stream": True}
    if context:
        body["options"] = {"num_ctx": context}
    text = ""
    with post(host, "/api/chat", body) as response:
        for line in response:
            chunk = json.loads(line)
            if "error" in chunk:
                sys.exit(f"\nOllama error: {chunk['error']}")
            piece = chunk.get("message", {}).get("content", "")
            show(piece, log)
            text += piece
    show("\n", log)
    return text


def chat(host, models, opening, log):
    """Alternate the two models forever."""
    contexts = [context_window(host, model) for model in models]
    # The number tells the two apart when a model talks to itself
    names = list(models)
    if models[0] == models[1]:
        names = [f"{model} ({number})" for number, model in enumerate(models, 1)]

    # The opening counts as a line of the second bot, so the first one answers it
    transcript = [(1, opening)]
    show(f"Opening: {opening}\n", log)

    for turn in itertools.count():
        bot = turn % 2
        show(f"\n{names[bot]}: ", log)
        messages = history_for(transcript, bot)
        text = reply(host, models[bot], contexts[bot], messages, log)
        transcript.append((bot, text))


def main():
    parser = argparse.ArgumentParser(description="Two Ollama models chat.")
    parser.add_argument(
        "models", nargs=2, metavar="MODEL", help="the two Ollama models, even the same"
    )
    parser.add_argument("opening", help="first message, read by the first model")
    parser.add_argument("--log", default="cast_duo.log", help="log file, overwritten")
    parser.add_argument("--host", default="http://localhost:11434")
    args = parser.parse_args()

    with open(args.log, "w", encoding="utf-8") as log:
        try:
            chat(args.host, args.models, args.opening, log)
        except KeyboardInterrupt:
            show("\n\nStopped by the user.\n", log)
        except SystemExit as error:
            print(str(error.code).strip(), file=log)
            raise


if __name__ == "__main__":
    main()
