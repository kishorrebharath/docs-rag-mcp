import pytest

from docs_rag_mcp.chunker import chunk_text, load_folder


def test_splits_by_markdown_heading():
    text = "# Setup\nInstall the package.\n\n# Usage\nRun the server."
    chunks = chunk_text(text, "guide.md")
    assert [c.heading for c in chunks] == ["Setup", "Usage"]
    assert chunks[0].text == "Install the package."


def test_long_section_is_windowed_with_overlap():
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(words, "long.txt", max_words=10, overlap_words=2)
    assert [len(c.text.split()) for c in chunks] == [10, 10, 9]
    # The last two words of one chunk start the next one.
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
    assert chunks[-1].text.split()[-1] == "w24"


def test_chunk_ids_are_unique_per_file():
    chunks = chunk_text("# A\none two\n# B\nthree four", "x.md")
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("max_words,overlap", [(0, 0), (10, 10), (10, -1)])
def test_rejects_bad_window_sizes(max_words, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", "x.txt", max_words=max_words, overlap_words=overlap)


def test_load_folder_reads_supported_files_only(tmp_path):
    (tmp_path / "a.md").write_text("# Title\nhello")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.txt").write_text("world")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    sources = {c.source for c in load_folder(tmp_path)}
    assert sources == {"a.md", "nested/b.txt"}


def test_load_folder_rejects_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_folder(tmp_path / "missing")
