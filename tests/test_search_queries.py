from types import SimpleNamespace
from unittest.mock import Mock, patch

from paper_agent import PaperAgent


def test_repeated_queries_do_not_displace_distinct_searches():
    agent = SimpleNamespace(
        prompts={"generate_query": "{user_query}"},
        user_query="topic",
        templates={"search_template": r"<q>(.*?)</q>"},
        crawler=Mock(),
        search_queries=2,
        search_paper=Mock(),
    )
    agent.crawler.infer.return_value = "<q>alpha</q><q> alpha </q><q> </q><q>beta</q><q>gamma</q>"
    with patch.object(PaperAgent, "do_parallel") as dispatch:
        PaperAgent.search(agent)
    dispatch.assert_called_once_with(agent.search_paper, (["alpha", "beta"],), 2)
