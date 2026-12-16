import pytest

from memex_mcp.rights import AccessDenied, NotFound
from memex_mcp.service import IndexLine, Memex
from tests.conftest import ALICE, BOB, GUEST, Origin


def test_profile_is_an_unindexed_personal_note(memex: Memex) -> None:
    path = "alice/profile.md"
    assert memex.index_sections(ALICE, path)["index"] is None
    created = memex.create(ALICE, path, "# Alice\n\nPineapple")
    assert created.get("index") is None
    assert memex.search(ALICE, "pineapple")["hits"][0]["path"] == path
    assert memex.search(BOB, "pineapple")["hits"] == []
    with pytest.raises(NotFound):
        memex.edit(BOB, path, "Pineapple", "Orange")
    memex.edit(ALICE, path, "Pineapple", "Orange")
    memex.delete(ALICE, path, memex.read(ALICE, path)["version"])
    with pytest.raises(NotFound):
        memex.read(ALICE, path)


@pytest.mark.parametrize(
    "path",
    [
        "household/profile.md",
        "alice/memory/new.md",
        "alice/workspace/new.md",
        "alice/archive/new.md",
    ],
)
def test_writes_stay_in_wiki_or_own_profile(memex: Memex, path: str) -> None:
    with pytest.raises(AccessDenied):
        memex.create(ALICE, path, "# Test", IndexLine("Notes", "simple", "topic"))
    with pytest.raises(AccessDenied):
        memex.index_sections(ALICE, path)
    assert not (memex.root / path).exists()


def test_household_can_share_notes_without_a_shared_profile(memex: Memex) -> None:
    created = memex.create(
        GUEST, "household/wiki/home/bins.md", "# Bins", IndexLine("Notes", "bin day", "shared")
    )
    assert created.get("index") == "household/wiki/home/_index.md"
    with pytest.raises(AccessDenied):
        memex.create(GUEST, "household/profile.md", "# Guest")


def test_workspace_is_local_even_through_aliases(memex: Memex, origin: Origin) -> None:
    path = "alice/workspace/review.md"
    origin.commit("private workspace", {path: "# Hidden\n\nlemurspindle"})
    assert memex.refresh()
    assert not memex.search(ALICE, "lemurspindle")["hits"]
    memex.index.rebuild(memex.root)
    assert not memex.search(ALICE, "lemurspindle")["hits"]
    assert "workspace" not in {e["name"] for e in memex.list(ALICE, "alice")["entries"]}
    (memex.root / "alice/wiki/alias.md").symlink_to("../workspace/review.md")
    (memex.root / "alice/wiki/alias").symlink_to("../workspace")
    (memex.root / "alice/wiki/root").symlink_to("..")
    assert "workspace" not in {
        e["name"] for e in memex.list(ALICE, "alice", "wiki/root")["entries"]
    }
    for folder in ("workspace", "wiki/alias"):
        with pytest.raises(NotFound):
            memex.list(ALICE, "alice", folder)
    for note in (path, "alice/wiki/alias.md", "alice/wiki/alias/review.md"):
        with pytest.raises(NotFound):
            memex.read(ALICE, note)


@pytest.mark.parametrize("folder", ["archive", "memory"])
def test_history_is_read_only(memex: Memex, origin: Origin, folder: str) -> None:
    path = f"alice/{folder}/legacy.md"
    origin.commit("existing history", {path: "# History\n\noldreference"})
    assert memex.refresh()
    note = memex.read(ALICE, path)
    hit = memex.search(ALICE, "oldreference")["hits"][0]
    assert hit["path"] == path
    assert hit["archived"] == note["archived"] == (folder == "archive")
    with pytest.raises(AccessDenied):
        memex.edit(ALICE, path, "oldreference", "newreference")
    with pytest.raises(AccessDenied):
        memex.delete(ALICE, path, note["version"])
