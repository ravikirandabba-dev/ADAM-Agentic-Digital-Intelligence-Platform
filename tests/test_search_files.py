"""
Regression Tests for Read-Only Metadata File Search (DesktopTools.search_files).
Uses isolated tmp_path fixtures so no real user files are opened or read.
Covers:
1. Tool registration & no conflict with find_and_open_file.
2. Gemini function declaration schema export.
3. Natural-language tool selection (Gemini chooses search_files).
4. Downloads folder alias selection.
5. .txt extension filtering (and normalization of 'txt' -> '.txt').
6. Newest-first modification-time sorting (and alphabetical sorting + limit).
7. Invalid paths, unknown folder aliases, invalid limits, and unsafe extensions rejected.
8. Permission restrictions & workstation lock respected.
9. Metadata-only guarantee: os.startfile() is never called and file contents are never read.
10. Tool-result delivery back to Gemini produces truthful filename response.
"""

import builtins
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from adam.integrations import ToolStatus, build_default_registry
from adam.models import GeminiModelAdapter
from adam.tools import DesktopTools, SearchFilesArgs


def _make_fake_gemini_response(text: str = "", function_calls=None):
    parts = []
    if text:
        parts.append(SimpleNamespace(text=text, function_call=None))
    for fc in (function_calls or []):
        parts.append(SimpleNamespace(text=None, function_call=fc))
    content = SimpleNamespace(role="model", parts=parts)
    candidate = SimpleNamespace(content=content)
    return SimpleNamespace(candidates=[candidate], text=text, function_calls=function_calls or [])


# -----------------------------------------------------------------------------
# 1 & 2. Registration and Gemini Function Declaration
# -----------------------------------------------------------------------------

def test_search_files_registered_alongside_find_and_open_file():
    reg = build_default_registry()
    search_spec = reg.get("search_files")
    open_spec = reg.get("find_and_open_file")

    assert search_spec is not None
    assert open_spec is not None
    assert search_spec.permission_grant == "file_search"
    assert search_spec.connector_id == "local_desktop"
    assert "without opening" in search_spec.description.lower()
    assert "explicitly asks to open" in open_spec.description.lower()


def test_gemini_declaration_exports_search_files_schema():
    reg = build_default_registry()
    gtools = reg.get_gemini_tools()
    assert len(gtools) == 1
    decls = {d.name: d for d in gtools[0].function_declarations}
    assert "search_files" in decls
    params = decls["search_files"].parameters_json_schema
    assert set(["folder", "query", "extension", "sort_by", "limit"]).issubset(params["properties"].keys())


# -----------------------------------------------------------------------------
# 3, 4, 5, 6. Folder selection, .txt filtering, mtime sorting, limit
# -----------------------------------------------------------------------------

def test_search_files_downloads_txt_newest_first_metadata_only(tmp_path):
    downloads = tmp_path / "Downloads"
    documents = tmp_path / "Documents"
    downloads.mkdir()
    documents.mkdir()

    older_txt = downloads / "older.txt"
    newest_txt = downloads / "newest.txt"
    other_pdf = downloads / "newer_report.pdf"
    doc_txt = documents / "in_documents.txt"
    unsafe_ps1 = downloads / "script.ps1"

    for f in (older_txt, newest_txt, other_pdf, doc_txt, unsafe_ps1):
        f.write_text("PRIVATE CONTENT MUST NEVER BE READ", encoding="utf-8")

    now = time.time()
    os.utime(older_txt, (now - 300, now - 300))
    os.utime(newest_txt, (now - 60, now - 60))
    os.utime(other_pdf, (now - 10, now - 10))
    os.utime(doc_txt, (now, now))
    os.utime(unsafe_ps1, (now, now))

    real_open = builtins.open

    def _forbid_open(*args, **kwargs):
        raise AssertionError(f"search_files must NEVER open or read file contents: {args}")

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[documents, downloads]), \
         patch("adam.tools.os.startfile") as mock_start, \
         patch("builtins.open", side_effect=_forbid_open):
        result = DesktopTools.search_files(
            folder="downloads",
            extension="txt",
            sort_by="modified_desc",
            limit=2,
        )

    # Restore note: patch context exited safely
    assert builtins.open is real_open
    mock_start.assert_not_called()
    assert result["success"] is True
    assert result["count"] == 2
    assert [m["name"] for m in result["matches"]] == ["newest.txt", "older.txt"]
    assert "newest.txt" in result["spoken_summary"]
    assert "PRIVATE CONTENT" not in str(result)


def test_search_files_query_and_name_sorting(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    (downloads / "zebra_notes.txt").write_text("z", encoding="utf-8")
    (downloads / "alpha_notes.txt").write_text("a", encoding="utf-8")
    (downloads / "other.txt").write_text("o", encoding="utf-8")

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.os.startfile") as mock_start:
        result = DesktopTools.search_files(folder="downloads", query="notes", sort_by="name", limit=5)

    mock_start.assert_not_called()
    assert result["success"] is True
    assert [m["name"] for m in result["matches"]] == ["alpha_notes.txt", "zebra_notes.txt"]


def test_search_files_no_matches_returns_truthful_message(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]):
        result = DesktopTools.search_files(folder="downloads", extension=".txt")

    assert result["success"] is True
    assert result["count"] == 0
    assert result["matches"] == []
    assert "didn't find" in result["spoken_summary"].lower()


# -----------------------------------------------------------------------------
# 7. Argument validation & safety rejections
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("bad_kwargs", [
    {"folder": "C:\\Windows"},
    {"folder": "../secret"},
    {"query": "../secret.txt"},
    {"query": "sub/file.txt"},
    {"query": "C:\\win.ini"},
    {"extension": ".exe"},
    {"extension": "ps1"},
    {"extension": ".bat"},
    {"limit": 0},
    {"limit": 50},
    {"sort_by": "random"},
])
def test_search_files_rejects_invalid_and_unsafe_args(bad_kwargs):
    with pytest.raises(ValidationError):
        SearchFilesArgs(**bad_kwargs)

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.os.startfile") as mock_start:
        res = DesktopTools.search_files(**bad_kwargs)
        assert res["success"] is False
        assert res["matches"] == []
        mock_start.assert_not_called()


# -----------------------------------------------------------------------------
# 8. Permission & workstation lock enforcement
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_search_files_respects_permission_and_lock():
    reg = build_default_registry()

    with patch("adam.integrations.permissions.is_workstation_locked", return_value=True), \
         patch("adam.permissions.PermissionsManager.pause_when_locked", return_value=True):
        res_locked = await reg.execute("search_files", {"folder": "downloads", "extension": ".txt"})
        assert res_locked.success is False
        assert res_locked.status == ToolStatus.LOCKED

    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.check_grant", return_value=(False, "denied", "Permission disabled, sir.")):
        res_denied = await reg.execute("search_files", {"folder": "downloads", "extension": ".txt"})
        assert res_denied.success is False
        assert res_denied.status == ToolStatus.DENIED


# -----------------------------------------------------------------------------
# 9 & 10. Gemini tool selection & result delivery back to model (mocked)
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gemini_search_files_round_trip_returns_filename(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    old_f = downloads / "old_note.txt"
    new_f = downloads / "latest_note.txt"
    old_f.write_text("old", encoding="utf-8")
    new_f.write_text("new", encoding="utf-8")
    now = time.time()
    os.utime(old_f, (now - 500, now - 500))
    os.utime(new_f, (now - 20, now - 20))

    adapter = GeminiModelAdapter()
    reg = build_default_registry()

    fc = SimpleNamespace(
        name="search_files",
        args={"folder": "downloads", "extension": ".txt", "sort_by": "modified_desc", "limit": 1},
    )
    responses = [
        _make_fake_gemini_response(function_calls=[fc]),
        _make_fake_gemini_response(text="The most recently modified text file in your Downloads folder is latest_note.txt, sir."),
    ]
    captured_payloads = []

    def _fake_call(contents, config):
        captured_payloads.append(list(contents))
        return responses.pop(0)

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.os.startfile") as mock_start, \
         patch.object(adapter, "_call_genai_sync", side_effect=_fake_call):
        final_text, tool_results = await adapter.run_with_tools(
            [{"role": "user", "content": "Find the most recently modified text file in my Downloads folder and tell me its filename. Don't open it."}],
            "system",
            reg,
        )

    mock_start.assert_not_called()
    assert len(tool_results) == 1
    assert tool_results[0].tool_name == "search_files"
    assert tool_results[0].success is True
    assert tool_results[0].data["matches"][0]["name"] == "latest_note.txt"
    assert "latest_note.txt" in final_text
    assert len(captured_payloads) == 2
