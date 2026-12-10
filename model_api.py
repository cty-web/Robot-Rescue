"""Configurable multimodal model transport; no robot or evaluator access."""
import importlib.util
import json
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


class OpenAICompatibleClient:
    """OpenAI Chat Completions-compatible API, including local servers."""
    def __init__(self, endpoint, model, api_key=None, timeout=90, max_tokens=1000,
                 json_mode=False, extra_body=None):
        parsed = urlparse(endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ValueError('endpoint must be an absolute HTTP(S) URL')
        if parsed.scheme == 'http' and parsed.hostname not in ('localhost', '127.0.0.1', '::1'):
            raise ValueError('non-local endpoints must use HTTPS')
        if not model or timeout <= 0 or max_tokens <= 0:
            raise ValueError('model and positive timeout/max_tokens are required')
        self.endpoint, self.model, self.api_key = endpoint, model, api_key
        self.timeout, self.max_tokens, self.json_mode = timeout, max_tokens, json_mode
        self.extra_body = dict(extra_body or {})
        reserved = {'model', 'messages', 'max_tokens'}
        if reserved & self.extra_body.keys():
            raise ValueError('extra body cannot override model, messages or max_tokens')

    def complete(self, messages):
        body = {'model': self.model, 'messages': messages, 'max_tokens': self.max_tokens,
                **self.extra_body}
        if self.json_mode:
            body['response_format'] = {'type': 'json_object'}
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        request = urllib.request.Request(self.endpoint, data=json.dumps(body, ensure_ascii=False).encode(),
                                         headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'Model API HTTP {exc.code}') from None
        try:
            content = payload['choices'][0]['message']['content']
            if not isinstance(content, str):
                raise ValueError('model response content must be text')
            return content, payload.get('usage', {})
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('invalid model API response') from exc


def load_adapter(path, config):
    """Load trusted local adapter: create_client(config) -> object.complete(messages).

    complete returns (response_text, usage_dict), with OpenAI-style messages
    containing ordered text and data URL images. Adapter owns protocol/auth.
    """
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location('robot_rescue_model_adapter', path)
    if spec is None or spec.loader is None:
        raise ValueError('cannot load model adapter')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = module.create_client(config)
    if not callable(getattr(client, 'complete', None)):
        raise ValueError('adapter must implement complete(messages)')
    return client


def image_part(path):
    import base64
    path = Path(path)
    suffix = path.suffix.lower()
    mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
            '.webp': 'image/webp'}.get(suffix)
    if mime is None:
        raise ValueError('unsupported image type')
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}}

DEEPSEEK_ENDPOINT = 'https://api.deepseek.com/chat/completions'


def add_model_arguments(parser):
    parser.add_argument('--model', default='deepseek-flash', help='vision-capable model name')
    parser.add_argument('--api-url', default=DEEPSEEK_ENDPOINT,
                        help='full Chat Completions URL; local HTTP or remote HTTPS')
    parser.add_argument('--api-key-env', default='MODEL_API_KEY', help='environment variable containing the API key')
    parser.add_argument('--model-adapter', help='trusted local Python adapter for a different API protocol')
    parser.add_argument('--model-timeout', type=float, default=90)
    parser.add_argument('--model-max-tokens', type=int, default=1000)
    parser.add_argument('--json-mode', action='store_true', help='request JSON response format if supported')
    parser.add_argument('--model-extra-body', default='{}', help='JSON object of provider-specific request fields')


def client_from_args(args):
    import os
    extra = json.loads(args.model_extra_body)
    if not isinstance(extra, dict):
        raise ValueError('--model-extra-body must be a JSON object')
    key = os.environ.get(args.api_key_env)
    if not key and args.api_url == DEEPSEEK_ENDPOINT and not args.model_adapter:
        key = os.environ.get('DEEPSEEK_API_KEY')
        if not key:
            import getpass
            key = getpass.getpass('DeepSeek API key: ').strip()
        if not key:
            raise ValueError('DeepSeek API key is required')
    config = {'endpoint': args.api_url, 'model': args.model, 'api_key': key,
              'timeout': args.model_timeout, 'max_tokens': args.model_max_tokens,
              'json_mode': args.json_mode, 'extra_body': extra}
    if args.model_adapter:
        return load_adapter(args.model_adapter, config)
    if args.api_url == DEEPSEEK_ENDPOINT:
        config['json_mode'] = True
        config['extra_body'] = {'temperature': 0, 'thinking': {'type': 'disabled'}, **extra}
    return OpenAICompatibleClient(**config)
