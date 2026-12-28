import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_api import OpenAICompatibleClient, image_part, load_adapter


class ModelClientTests(unittest.TestCase):
    def test_compatible_provider_and_image_order(self):
        seen = []
        def request(req, timeout):
            seen.append((json.loads(req.data), req.get_header('Authorization'), timeout))
            return io.BytesIO(json.dumps({'choices': [{'message': {'content': '{"status":"ok"}'}}],
                                         'usage': {'total_tokens': 12}}).encode())
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'frame.png'
            image.write_bytes(b'frame')
            parts = [{'type': 'text', 'text': 'frame 1'}, image_part(image)]
            with patch('model_api.urllib.request.urlopen', side_effect=request):
                text, usage = OpenAICompatibleClient('https://provider.example/v1/chat/completions',
                    'vision-model', 'secret', extra_body={'temperature': 0}).complete(
                        [{'role': 'user', 'content': parts}])
        self.assertEqual(json.loads(text), {'status': 'ok'})
        self.assertEqual(usage['total_tokens'], 12)
        body, authorization, _ = seen[0]
        self.assertEqual(authorization, 'Bearer secret')
        self.assertEqual(body['messages'][0]['content'], parts)
        self.assertNotIn('thinking', body)
        self.assertNotIn('response_format', body)

    def test_local_server_without_key_and_remote_http_rejected(self):
        client = OpenAICompatibleClient('http://localhost:8000/v1/chat/completions', 'vision')
        with patch('model_api.urllib.request.urlopen', return_value=io.BytesIO(
                b'{"choices":[{"message":{"content":"{}"}}]}')) as send:
            client.complete([])
        self.assertIsNone(send.call_args.args[0].get_header('Authorization'))
        with self.assertRaises(ValueError):
            OpenAICompatibleClient('http://remote.example/v1/chat/completions', 'vision')

    def test_custom_protocol_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'adapter.py'
            path.write_text('class Client:\n    def complete(self, messages):\n        return "{}", {"count": len(messages)}\n\ndef create_client(config):\n    return Client()\n')
            client = load_adapter(path, {'model': 'custom'})
            self.assertEqual(client.complete([{'role': 'user'}]), ('{}', {'count': 1}))

    def test_reject_reserved_fields_and_malformed_response(self):
        with self.assertRaises(ValueError):
            OpenAICompatibleClient('https://provider.example/chat', 'vision', extra_body={'messages': []})
        with patch('model_api.urllib.request.urlopen', return_value=io.BytesIO(b'{}')):
            with self.assertRaises(ValueError):
                OpenAICompatibleClient('https://provider.example/chat', 'vision').complete([])


if __name__ == '__main__':
    unittest.main()
