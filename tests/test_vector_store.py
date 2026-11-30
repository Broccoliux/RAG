import pytest
from torch import chunk

from src.models import Chunk
from src.vector_store import InMemoryVectorStore


def test_add_stores_chunks_and_embeddings():
    store = InMemoryVectorStore()

    chunks = [
        Chunk(
            id="chunk-1",
            document_id="doc-1",
            content="Python is a programming language.",
        ),
        Chunk(
            id="chunk-2",
            document_id="doc-1",
            content="RAG retrieves relevant information.",
        ),
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    store.add(chunks, embeddings)

    assert len(store._chunks) == 2
    assert store._embeddings.shape == (2, 3)



def test_add_rejects_mismatched_chunks_and_embeddings():
    store = InMemoryVectorStore()

    chunks = [
        Chunk(
            id="chunk-1",
            document_id="doc-1",
            content="Python is useful.",
        ),
        Chunk(
            id="chunk-2",
            document_id="doc-1",
            content="RAG retrieves information.",
        ),
    ]

    embeddings = [[1.0, 0.0, 0.0]]

    with pytest.raises(
        ValueError,
        match="Each chunk must have exactly one embedding",
    ):
        store.add(chunks, embeddings)




def test_add_rejects_mismatched_embedding_dimensions():
    store = InMemoryVectorStore()

    chunks = [
        Chunk(
            id="chunk-1",
            document_id="doc-1",
            content="First chunk.",
        ),
        Chunk(
            id="chunk-2",
            document_id="doc-1",
            content="Second chunk.",
        ),
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [1.0, 0.0],
    ]

    with pytest.raises(
    ValueError,
    match="All embeddings must have the same dimensions",
):
        store.add(chunks, embeddings)




        @pytest.mark.parametrize(
            "embedding",
            [
                [1.0, float("nan"), 0.0],

                [1.0, float("inf"), 0.0],
                
                [1.0, float("-inf"), 0.0],
            ],
        )
        def test_add_rejects_non_finite_embeddings(embedding):
            store = InMemoryVectorStore()

            chunk = chunk(
                id="chunk-1",
                document_id="doc-1",
                content="test chunk",
            )

            with pytest.raises(
                ValueError,
                match="finite values",
            ):
                store.add([chunk], [embedding])