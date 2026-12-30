import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest

from outage_detective.answer import SOURCES, explain, request
from outage_detective.models import Document, Hit


def hits(count: int) -> list[Hit]:
    return [
        Hit(document=Document(id=str(i), title=f"T{i}", text=f"Body {i}"), passage="", score=1)
        for i in range(count)
    ]


class FakeClient:
    def __init__(self, events=(), stop_reason="end_turn", error=None):
        self.sent = {}

        @asynccontextmanager
        async def stream(**kwargs):
            self.sent = kwargs
            if error:
                raise error

            class Stream:
                async def __aiter__(self):
                    for event in events:
                        yield event

                async def get_final_message(self):
                    return NS(stop_reason=stop_reason)

            yield Stream()

        self.beta = NS(messages=NS(stream=stream))


def collect(client, found):
    async def run():
        return [e async for e in explain(client, "model", "it is down", found, [])]

    return asyncio.run(run())


def test_reports_are_sent_as_citable_documents():
    content = request("it is down", hits(SOURCES + 3), [])[0]["content"]
    assert [b["type"] for b in content] == ["document"] * SOURCES + ["text"]
    assert all(b["citations"] == {"enabled": True} for b in content[:-1])
    assert "it is down" in content[-1]["text"]


def test_text_and_citations_are_streamed_in_order():
    citation = NS(type="char_location", cited_text=" Body 1 ", document_index=1)
    client = FakeClient([NS(type="text", text="A disk"), NS(type="citation", citation=citation)])
    events = collect(client, hits(2))
    assert [(e.type, e.text, e.source) for e in events] == [
        ("text", "A disk", None),
        ("citation", "Body 1", 1),
        ("done", "", None),
    ]


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_an_unfinished_answer_is_reported(reason):
    assert collect(FakeClient(stop_reason=reason), hits(1))[-1].type == "error"


def test_api_errors_become_events():
    sent = httpx2.Request("POST", "https://api.anthropic.com")
    limited = anthropic.RateLimitError("x", response=httpx2.Response(429, request=sent), body=None)
    assert "rate limit" in collect(FakeClient(error=limited), hits(1))[0].text
    offline = anthropic.APIConnectionError(request=sent)
    assert "reach" in collect(FakeClient(error=offline), hits(1))[0].text


def test_nothing_is_sent_without_evidence():
    client = FakeClient()
    assert collect(client, [])[0].type == "error"
    assert client.sent == {}
