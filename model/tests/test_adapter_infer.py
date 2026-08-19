"""adapter_infer: VL generate messages, no torch."""

from suture_model.adapter_infer import eval_messages
from suture_model.schema import SYSTEM_PROMPT
from suture_model.dataset_builder import USER_PROMPT


def test_eval_messages_two_image_placeholders():
    msgs = eval_messages()
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user"]
    user = msgs[1]["content"]
    assert sum(1 for p in user if p.get("type") == "image") == 2
    texts = [p["text"] for p in user if p.get("type") == "text"]
    assert USER_PROMPT in texts
    sys_text = msgs[0]["content"][0]["text"]
    assert sys_text == SYSTEM_PROMPT
    assert "assistant" not in roles
