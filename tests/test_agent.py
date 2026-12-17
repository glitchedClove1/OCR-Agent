import json
from types import SimpleNamespace as NS

from PIL import Image

from ocr_agent.agent import calculate, crop_lines, numbered_lines, run_agent
from ocr_agent.text import TextBox


def tb(text, x0, y0, x1, y1):
    return TextBox(text, (x0, y0, x1, y1))


BOXES = [tb("KOPI", 10, 10, 60, 30), tb("13,636", 200, 10, 260, 30),
         tb("PB1", 10, 40, 50, 60), tb("1,364", 200, 40, 260, 60),
         tb("TOTAL", 10, 70, 70, 90), tb("15,00", 200, 70, 260, 90)]


def test_calculate():
    assert calculate("13,636 + 1364") == "15000"
    assert calculate("2 x 12000") == "24000"
    assert calculate("10 / 4") == "2.50"
    assert calculate("__import__('os')").startswith("error")


def test_numbered_lines_and_crop():
    lines = numbered_lines(BOXES)
    assert [l.text for l in lines] == ["KOPI 13,636", "PB1 1,364", "TOTAL 15,00"]
    assert lines[2].box == (10, 70, 260, 90)
    crop = crop_lines(Image.new("RGB", (300, 120)), lines, 3, 3)
    assert crop.height >= 2 * 20 and crop.width > 250        # zoomed, full receipt width


def _resp(content="", calls=None):
    return NS(message=NS(content=content, tool_calls=calls), prompt_eval_count=1, eval_count=1)


def _call(name, **args):
    return NS(function=NS(name=name, arguments=args), model_dump=lambda: {"function": {"name": name, "arguments": args}})


class FakeClient:
    """1st answer: total 1500 (fails). Then asks to re-read line 3, then DONE, then answers 15000."""
    def __init__(self):
        self.script = [
            _resp(json.dumps({"items": [{"name": "KOPI", "price": 13636}], "subtotal": 13636, "tax": 1364,
                              "total": 1500})),
            _resp(calls=[_call("reread_lines", first=3, last=3)]),
            _resp("DONE"),
            _resp(json.dumps({"items": [{"name": "KOPI", "price": 13636}], "subtotal": 13636, "tax": 1364,
                              "total": 15000})),
        ]
        self.calls = []

    def chat(self, **kw):
        self.calls.append(kw)
        return self.script.pop(0)


class FakeOcr:
    def read(self, image):
        return [tb("TOTAL", 0, 0, 50, 20), tb("15,000", 100, 0, 160, 20)]


def test_agent_rereads_and_fixes_total():
    client = FakeClient()
    res = run_agent(Image.new("RGB", (300, 120)), BOXES, FakeOcr(), "fake", client=client)
    assert res.used_agent and res.passed_checks and res.data.total == 15000
    assert res.first_check_errors and res.attempts == 2
    assert res.tool_calls[0]["name"] == "reread_lines" and "15,000" in res.tool_calls[0]["result"]
    assert "tools" in client.calls[1] and "format" in client.calls[3]


def test_agent_stops_after_first_answer_when_checks_pass():
    client = FakeClient()
    client.script = [client.script[3]]
    res = run_agent(Image.new("RGB", (300, 120)), BOXES, FakeOcr(), "fake", client=client)
    assert not res.used_agent and res.attempts == 1 and len(client.calls) == 1


def test_amount_spans_finds_amount_lines():
    from ocr_agent.agent import Line, amount_spans
    from ocr_agent.schema import ReceiptData
    lines = [Line(t, (0, 0, 1, 1)) for t in ["SHOP", "KOPI 13,636", "PB1 1,364", "Total: 15,00", "THANK YOU"]]
    assert amount_spans(lines, ReceiptData(subtotal=13636)) == [(2, 4)]


def test_fallback_rereads_when_model_calls_no_tool():
    client = FakeClient()
    client.script[1] = _resp("Okay, let's think about this for a very long time...")   # no tool call
    del client.script[2]
    res = run_agent(Image.new("RGB", (300, 120)), BOXES, FakeOcr(), "fake", client=client)
    assert res.auto_rereads == 1 and res.data.total == 15000
    final_msgs = client.calls[-1]["messages"]
    assert not any("very long time" in m["content"] for m in final_msgs)          # free text dropped
    assert any("zoomed into the photo" in m["content"] for m in final_msgs)


def test_t1_t2_switches():
    client = FakeClient()
    run_agent(Image.new("RGB", (300, 120)), BOXES, FakeOcr(), "fake", client=client, fixes=frozenset({"T1", "T2"}))
    tool_call = client.calls[1]
    assert tool_call["options"]["num_predict"] == 800
    assert any(m["content"].endswith("/no_think") for m in tool_call["messages"] if m["role"] == "user")


def test_prompt_size_recorded_per_call():
    client = FakeClient()
    res = run_agent(Image.new("RGB", (300, 120)), BOXES, FakeOcr(), "fake", client=client)
    assert len(res.call_prompt_tokens) == len(client.calls) == 4
