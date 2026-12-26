from typing import override

import pytest

from ragdologist.models.api.search import SearchResElement
from ragdologist.services.retriever.base_retriever import BaseRetriever
from ragdologist.services.retriever.rrf_retriever import RRFRetriever
from ragdologist.types import JsonValue


class FakeRetriever(BaseRetriever):
    def __init__(self, results: list[SearchResElement] | None = None):
        self.results = results or []
        self.added_calls: list[tuple[str, list[str], list[str]]] = []
        self.deleted_docs: list[str] = []
        self.last_search_args: tuple[
            str,
            int,
            dict[str, JsonValue | list[JsonValue]] | None,
            float | None,
            float | None,
        ] | None = None
        self.last_timeline_args: tuple[
            dict[str, JsonValue | list[JsonValue]] | None,
            float | None,
            float | None,
        ] | None = None

    @override
    def add_records(
        self,
        doc_id: str,
        record_ids: list[str],
        records: list[str],
        metadatas: list[dict[str, JsonValue]] | None = None,
    ) -> None:
        self.added_calls.append((doc_id, record_ids, records))

    @override
    def del_doc(self, doc_id: str) -> None:
        self.deleted_docs.append(doc_id)

    @override
    def search(
        self,
        query: str,
        nb_results: int = 3,
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> list[SearchResElement]:
        self.last_search_args = (query, nb_results, metadata_filters, start_time, end_time)
        return self.results[:nb_results]
    
    @override
    def get_incident_timeline(
        self,
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> list[SearchResElement]:
        self.last_timeline_args = (metadata_filters, start_time, end_time)
        return self.results


def _make_elem(record_id: str, doc_id: str = "doc-1") -> SearchResElement:
    return SearchResElement(record_id=record_id, doc_id=doc_id, extract=f"text-{record_id}")


## Tests de __init__()

def test_init_empty_retrievers_raises() -> None:
    with pytest.raises(ValueError, match="at least one retriever"):
        RRFRetriever(retrievers=[])


## Tests de délégation (add_records / del_doc)

def test_add_records_delegates_to_all_retrievers() -> None:
    r1, r2 = FakeRetriever(), FakeRetriever()
    rrf = RRFRetriever(retrievers=[r1, r2])

    rrf.add_records("doc-1", ["rec-1"], ["hello"])

    assert r1.added_calls == [("doc-1", ["rec-1"], ["hello"])]
    assert r2.added_calls == [("doc-1", ["rec-1"], ["hello"])]


def test_del_doc_delegates_to_all_retrievers() -> None:
    r1, r2 = FakeRetriever(), FakeRetriever()
    rrf = RRFRetriever(retrievers=[r1, r2])

    rrf.del_doc("doc-42")

    assert r1.deleted_docs == ["doc-42"]
    assert r2.deleted_docs == ["doc-42"]


## Tests de search()

def test_search_deduplicates_and_boosts_overlap() -> None:
    # r1 classe: A (#1), B (#2), C (#3)
    # r2 classe: D (#1), B (#2), A (#3)
    # Avec k=60 :
    #   A = 1/61 + 1/63
    #   B = 1/62 + 1/62  (légèrement en dessous de A)
    #   D = 1/61
    #   C = 1/63
    r1 = FakeRetriever([_make_elem("A"), _make_elem("B"), _make_elem("C")])
    r2 = FakeRetriever([_make_elem("D"), _make_elem("B"), _make_elem("A")])
    rrf = RRFRetriever(retrievers=[r1, r2], k=60)

    results = rrf.search("timeout error", nb_results=4)

    assert [e.record_id for e in results] == ["A", "B", "D", "C"]


def test_search_respects_nb_results_limit() -> None:
    r1 = FakeRetriever([_make_elem("A"), _make_elem("B"), _make_elem("C")])
    r2 = FakeRetriever([_make_elem("D"), _make_elem("E")])
    rrf = RRFRetriever(retrievers=[r1, r2], k=60)

    results = rrf.search("query", nb_results=2)

    assert len(results) == 2


def test_search_uses_fetch_k_factor_with_minimum_30() -> None:
    r1 = FakeRetriever()
    rrf = RRFRetriever(retrievers=[r1], fetch_k_factor=5)

    rrf.search("q", nb_results=3)
    assert r1.last_search_args == ("q", 30, None, None, None)  # max(3 * 5, 30) = 30

    rrf.search("q", nb_results=10)
    assert r1.last_search_args == ("q", 50, None, None, None)  # max(10 * 5, 30) = 50


def test_search_handles_empty_results() -> None:
    r1, r2 = FakeRetriever([]), FakeRetriever([])
    rrf = RRFRetriever(retrievers=[r1, r2])

    assert rrf.search("nothing here", nb_results=5) == []


def test_search_respects_custom_k() -> None:
    # A est #1 uniquement dans r1 : 1/(k+1)
    # B est #2 dans r1 et #2 dans r2 : 2/(k+2)
    # Avec k=10 : A = 1/11 (~0.091), B = 2/12 (~0.167) -> B devant A
    # Avec k=0  : A = 1/1 (1.0), B = 2/2 (1.0)
    r1 = FakeRetriever([_make_elem("A"), _make_elem("B")])
    r2 = FakeRetriever([_make_elem("C"), _make_elem("B")])
    rrf = RRFRetriever(retrievers=[r1, r2], k=10)

    results = rrf.search("query", nb_results=3)
    assert results[0].record_id == "B"
    assert results[1].record_id == "A"
    assert results[2].record_id == "C"


## Tests sur metadata filters

def test_search_forwards_metadata_filters_to_all_retrievers() -> None:
    r1 = FakeRetriever([_make_elem("A")])
    r2 = FakeRetriever([_make_elem("B")])
    rrf = RRFRetriever(retrievers=[r1, r2])

    filters: dict[str, JsonValue | list[JsonValue]] = {
        "env": "prod",
        "level": ["ERROR", "CRITICAL"],
    }
    rrf.search("timeout", nb_results=3, metadata_filters=filters)

    assert r1.last_search_args == ("timeout", 30, filters, None, None)
    assert r2.last_search_args == ("timeout", 30, filters, None, None)


def test_search_forwards_none_metadata_filters_by_default() -> None:
    r1 = FakeRetriever()
    r2 = FakeRetriever()
    rrf = RRFRetriever(retrievers=[r1, r2])

    rrf.search("timeout", nb_results=3)

    assert r1.last_search_args == ("timeout", 30, None, None, None)
    assert r2.last_search_args == ("timeout", 30, None, None, None)


## Tests sur le filtrage temporel (start_time / end_time)

def test_search_forwards_time_range_to_all_retrievers() -> None:
    r1 = FakeRetriever([_make_elem("A")])
    r2 = FakeRetriever([_make_elem("B")])
    rrf = RRFRetriever(retrievers=[r1, r2])

    filters: dict[str, JsonValue | list[JsonValue]] = {"env": "prod"}
    rrf.search(
        "timeout",
        nb_results=3,
        metadata_filters=filters,
        start_time=1000.0,
        end_time=2000.0,
    )

    assert r1.last_search_args == ("timeout", 30, filters, 1000.0, 2000.0)
    assert r2.last_search_args == ("timeout", 30, filters, 1000.0, 2000.0)

## Tests de get_incident_timeline()

def test_get_incident_timeline_delegates_to_first_retriever_and_forwards_args() -> None:
    expected = [_make_elem("rec-1"), _make_elem("rec-2")]
    r1 = FakeRetriever(expected)
    r2 = FakeRetriever([_make_elem("rec-other")])
    rrf = RRFRetriever(retrievers=[r1, r2])

    filters: dict[str, JsonValue | list[JsonValue]] = {
        "env": "prod",
        "level": ["ERROR", "CRITICAL"],
    }
    res = rrf.get_incident_timeline(
        metadata_filters=filters,
        start_time=1000.0,
        end_time=2000.0,
    )

    assert res == expected
    assert r1.last_timeline_args == (filters, 1000.0, 2000.0)
    assert r2.last_timeline_args is None


def test_get_incident_timeline_forwards_none_by_default() -> None:
    r1 = FakeRetriever([_make_elem("rec-1")])
    r2 = FakeRetriever()
    rrf = RRFRetriever(retrievers=[r1, r2])

    rrf.get_incident_timeline()

    assert r1.last_timeline_args == (None, None, None)
    assert r2.last_timeline_args is None


def test_get_incident_timeline_returns_empty_when_retriever_has_no_results() -> None:
    r1 = FakeRetriever([])
    r2 = FakeRetriever([_make_elem("ignored")])
    rrf = RRFRetriever(retrievers=[r1, r2])

    assert rrf.get_incident_timeline() == []
