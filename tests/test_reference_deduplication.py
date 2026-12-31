import importlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch


def test_reference_is_reserved_once_across_parent_papers():
    # Avoid loading the local paper database and model for this worker test.
    with patch.dict(sys.modules, {"models": Mock(), "utils": Mock()}):
        module = importlib.import_module("paper_agent")

    agent_lock = threading.Lock()
    simultaneous_reads = threading.Barrier(2)

    class SeenIds(list):
        def __contains__(self, value):
            seen = super().__contains__(value)
            # Force the lost check/add race when reads are not serialized.
            if not agent_lock.locked():
                simultaneous_reads.wait(timeout=5)
            return seen

    seen = SeenIds()
    agent = SimpleNamespace(lock=agent_lock, root=SimpleNamespace(extra={"touch_ids": seen}),
                            prompts={"get_selected": "{title}"}, user_query="topic")
    paper = {"arxiv_id": "1234.56789", "abstract": "example"}

    def expand(section):
        prompts, sources = [], []
        module.PaperAgent.search_ref(agent, [(section, "shared")], prompts, sources, threading.Lock())
        assert len(prompts) == len(sources)
        return prompts

    with patch.object(module, "search_paper_by_title", return_value=paper):
        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(expand, ["one", "two"]))
    assert seen == ["1234.56789"]
    assert sorted(results) == [[], ["shared"]]
