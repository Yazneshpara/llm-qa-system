import pytest

from qa.chunking import chunk_documents, chunk_text, load_documents, overlap_tail, split_text


def test_short_text_is_one_chunk():
    assert split_text("hello   world\n\nagain", size=100, overlap=10) == ["hello world again"]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n ", size=100, overlap=10) == []


def test_chunks_respect_size_and_do_not_split_words():
    words = [f"word{i}" for i in range(300)]
    chunks = split_text(" ".join(words), size=100, overlap=20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 100
        assert all(w in words for w in chunk.split())


def test_chunks_overlap_and_cover_all_words():
    words = [f"w{i}" for i in range(200)]
    chunks = split_text(" ".join(words), size=60, overlap=15)
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.split()) & set(b.split()), "consecutive chunks should share words"
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(words)


def test_word_longer_than_size_still_terminates():
    chunks = split_text("x" * 250, size=100, overlap=10)
    assert "".join(chunks) == "x" * 250


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size=size, overlap=overlap)


def test_load_documents_only_reads_supported_files(docs_dir):
    docs = load_documents(docs_dir)
    assert sorted(docs) == ["pets.md", "space.txt"]


def test_load_documents_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def test_chunk_ids_are_unique_and_traceable(docs_dir):
    chunks = chunk_documents(load_documents(docs_dir), size=30, overlap=5)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.id.startswith(c.source + "#") for c in chunks)


MARKDOWN = """# Travel Policy

## Hotels

Hotels are capped at 180 euros a night. In Paris the cap is 250 euros.

## Meals

You get 60 euros a day for meals.
"""


def test_chunk_text_keeps_sections_apart_and_adds_headings():
    chunks = chunk_text(MARKDOWN, size=800, overlap=100)
    assert len(chunks) == 2
    assert chunks[0].startswith("Travel Policy\nHotels\n\n") and "250 euros" in chunks[0]
    assert chunks[1].startswith("Travel Policy\nMeals\n\n") and "Hotels" not in chunks[1]


def test_chunk_text_never_goes_over_the_maximum_size():
    body = "\n\n".join(f"Paragraph {i} has a few words. It also has a second sentence." for i in range(80))
    text = "# Big Document\n\n## Section\n\n" + body + "\n\n" + "word " * 400
    for size, overlap in [(800, 150), (300, 60), (120, 20)]:
        chunks = chunk_text(text, size=size, overlap=overlap)
        assert len(chunks) > 1
        assert max(len(c) for c in chunks) <= size


def test_chunk_text_overlaps_whole_sentences():
    paragraphs = [f"Fact {i} is short. Detail {i} follows it." for i in range(20)]
    chunks = chunk_text("\n\n".join(paragraphs), size=200, overlap=60)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:]):
        carried = b.split("\n\n")[0]
        assert a.split("\n\n")[-1].endswith(carried)


def test_plain_text_without_headings():
    assert chunk_text("Just one line of text.", size=100, overlap=10) == ["Just one line of text."]


def test_overlap_tail_takes_last_sentences_only():
    assert overlap_tail("One. Two two. Three three three.", 20) == "Three three three."
    assert overlap_tail("One. Two.", 0) == ""
