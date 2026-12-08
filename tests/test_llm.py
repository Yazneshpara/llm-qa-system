from types import SimpleNamespace

from qa.llm import OpenAIChat


class RecordingClient:
    def __init__(self):
        self.kwargs = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.kwargs = kwargs
        message = SimpleNamespace(content="hello")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_temperature_is_left_out_by_default():
    client = RecordingClient()
    assert OpenAIChat("gpt-6.2-astra", client=client).complete("sys", "user") == "hello"
    assert "temperature" not in client.kwargs
    assert "response_format" not in client.kwargs


def test_temperature_and_json_mode_are_sent_when_asked():
    client = RecordingClient()
    OpenAIChat("gpt-4o-mini", client=client, temperature=0).complete("sys", "user", json_mode=True)
    assert client.kwargs["temperature"] == 0
    assert client.kwargs["response_format"] == {"type": "json_object"}
