from utils.x_utils import add_save_jsonl, load_jsonl, save_jsonl


def test_jsonl_preserves_multiple_records_and_removes_lone_surrogates(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    save_jsonl([{"text": "Durban"}, {"nested": ["Café\ud800"]}], "out.jsonl")
    assert load_jsonl("out.jsonl") == [{"text": "Durban"}, {"nested": ["Café"]}]


def test_append_preserves_existing_rows_in_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_jsonl([{"n": 1}], "out.jsonl")
    add_save_jsonl([{"n": 2}, {"text": "Durban\udfff"}], "out.jsonl")
    assert load_jsonl("out.jsonl") == [{"n": 1}, {"n": 2}, {"text": "Durban"}]
