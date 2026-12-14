"""Exercise the English inference template distributed with the batch workflow."""

from prompt_kits.prompt_manager_final import get_manager


def test_inference_messages():
    manager = get_manager()
    assert "en" in manager.list_languages("infer_v3")
    text = "I love Durban and Kruger National Park."
    messages = manager.get_messages("infer_v3", "en", context=text)
    assert [message["role"] for message in messages] == ["system", "user"]
    assert text in messages[1]["content"]
