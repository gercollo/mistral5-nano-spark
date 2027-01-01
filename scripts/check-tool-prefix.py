#!/usr/bin/env python3
"""Check M5 tool prefix reuse across independent chats. Never executes a tool."""

import argparse
import json
import random
import secrets
import time
from urllib.request import Request, urlopen


def catalog(seed):
    rng = random.Random(seed)
    terms = 'red blue green grey black pink purple brown white yellow gold cyan olive orange silver'.split()
    tools = []
    for i in range(49):
        name = 'get_weather' if i == 0 else f'catalog_{i}'
        description = ('Get the weather for a city.' if i == 0 else
                       'Look up catalog tags, not weather. ' + ' '.join(rng.choices(terms, k=200)))
        tools.append({'type': 'function', 'function': {
            'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}},
                           'required': ['city'], 'additionalProperties': False}}})
    return tools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--model', default='NemoChonk-Nano-95B-A7B')
    args = parser.parse_args()
    seed = secrets.token_hex(8)
    system = {'role': 'system', 'content': f'{seed}\nUse get_weather for city weather.'}
    tools = catalog(seed)
    for i, city in enumerate(('Paris', 'Berlin', 'London')):
        user = {'role': 'user', 'content': f'{city}: call get_weather for this city now. No other output.'}
        payload = dict(model=args.model, messages=[system, user], tools=tools, tool_choice='auto',
                       temperature=0, reasoning_effort='none', max_tokens=96)
        request = Request(args.url.rstrip('/') + '/chat/completions', json.dumps(payload).encode(),
                          {'Content-Type': 'application/json'})
        start = time.monotonic()
        with urlopen(request, timeout=90) as response:
            data = json.load(response)
        elapsed = time.monotonic() - start
        usage = data['usage']
        prompt = usage['prompt_tokens']
        cached = usage['prompt_tokens_details']['cached_tokens']
        print(f'{city}: {cached}/{prompt} prompt tokens cached, {elapsed:.3f}s total')
        choice = data['choices'][0]
        calls = choice['message'].get('tool_calls') or []
        if choice['finish_reason'] != 'tool_calls' or len(calls) != 1:
            raise SystemExit('Expected exactly one tool call')
        fn = calls[0]['function']
        if fn['name'] != 'get_weather' or json.loads(fn['arguments']) != {'city': city}:
            raise SystemExit('Wrong tool or city')
        if i and not 0 < prompt - cached < 100:
            raise SystemExit('Tool prefix not reused. Check patch 06 and available prefix slots.')


if __name__ == '__main__':
    main()
