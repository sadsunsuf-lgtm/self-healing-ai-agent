"""Run with: pytest (no API key or internet needed)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from streamlit.testing.v1 import AppTest

import agents
import app

APP = str(Path(__file__).with_name("app.py"))
GOOD = json.dumps({"approved": True, "problems": [], "search_query": ""})


def bad(problem="The number 90% is not in source 1.", query=""):
    return json.dumps({"approved": False, "problems": [problem], "search_query": query})


def result(number):
    return {"title": f"Page {number}", "href": f"https://example.com/{number}", "body": f"Fact {number}"}


@pytest.fixture
def team(monkeypatch):
    """Stand-ins for the search and the AI. `reviews` are the critic's answers, in order."""
    st.cache_resource.clear()
    fake = SimpleNamespace(reviews=[GOOD], drafts=["Solar power is growing [1]."], searches=[], writing=[], checking=[], fail_at=None)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    for name in ("GROQ_MODEL", "REPORTS_PER_VISIT", "REPORTS_PER_DAY", "TAVILY_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def web(query):
        fake.searches.append(query)
        return [{"title": r["title"], "url": r["href"], "text": r["body"]} for r in [result(len(fake.searches))]]

    def pick(answers, used):
        return answers[min(len(used), len(answers)) - 1]

    def generate(self, messages, *_, **__):
        prompt = messages[0].content
        if fake.fail_at and len(fake.writing) + len(fake.checking) + 1 >= fake.fail_at[0]:
            raise fake.fail_at[1]
        checking = "strict fact checker" in prompt
        used = fake.checking if checking else fake.writing
        used.append(prompt)
        text = pick(fake.reviews if checking else fake.drafts, used)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    monkeypatch.setattr(agents, "search_web", web)
    monkeypatch.setattr(agents, "search_wikipedia", lambda query: [])
    monkeypatch.setattr("langchain_groq.ChatGroq._generate", generate)
    return fake


def run(topic="Solar power"):
    return list(agents.run_team(topic))[-1]


def ask_page(page, topic="Solar power"):
    page.text_input[0].set_value(topic)
    page.button[0].click()
    return page.run()


def error(message, status=None):
    problem = RuntimeError(message)
    problem.status_code = status
    return problem


# --- The agents ---

def test_good_draft_is_approved_at_once(team):
    state = run()
    assert state["approved"] and state["drafts"] == 1


def test_writer_and_critic_both_see_the_sources(team):
    run()
    assert "Fact 1" in team.writing[0] and "Fact 1" in team.checking[0]


def test_problems_go_back_to_the_writer(team):
    team.reviews = [bad(), GOOD]
    state = run()
    assert state["approved"] and state["drafts"] == 2
    assert "The number 90% is not in source 1." in team.writing[1]
    assert "Fact 1" in team.writing[1]


def test_critic_can_ask_for_a_new_search(team):
    team.reviews = [bad(query="solar costs"), GOOD]
    state = run()
    assert team.searches == ["Solar power", "solar costs"]
    assert "Fact 2" in team.writing[1] and len(state["sources"]) == 2


def test_stops_after_the_last_draft_without_approval(team):
    team.reviews = [bad()]
    state = run()
    assert state["drafts"] == agents.MAX_DRAFTS
    assert not state["approved"] and state["problems"]


@pytest.mark.parametrize("answer", [
    "READY", "This is NOT READY.", "", "[]", '{"approved": "yes"}',
    '{"approved": true, "problems": ["One number is invented."]}',
    '{"approved": false, "problems": []}',
])
def test_unclear_answers_are_never_an_approval(team, answer):
    team.reviews = [answer]
    state = run()
    assert not state["approved"] and state["problems"]


@pytest.mark.parametrize("draft, problem", [
    ("Solar power is growing.", "does not cite"),
    ("Solar power is growing [7].", "do not exist: 7"),
])
def test_wrong_citations_are_caught_even_if_the_critic_approves(team, draft, problem):
    team.drafts = [draft]
    state = run()
    assert not state["approved"] and problem in state["problems"][0]


def test_citation_styles():
    assert agents.clean_citations("A【1†L1-L5】 b [2, 3] c [4]") == "A[1] b [2][3] c [4]"


# --- Search ---

def test_wikipedia_is_the_backup(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    def broken(query):
        raise RuntimeError("blocked")

    page = {"title": "Solar", "url": "https://en.wikipedia.org/wiki/Solar", "text": "Fact"}
    monkeypatch.setattr(agents, "search_web", broken)
    monkeypatch.setattr(agents, "search_wikipedia", lambda query: [page])
    assert agents.find_sources("Solar") == ([page], "Wikipedia")


def test_tavily_is_used_first_when_there_is_a_key(monkeypatch):
    sent = {}

    def post(url, **options):
        sent.update(options, url=url)
        results = [{"title": "Solar", "url": "https://solar.com", "content": "Fact"}]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": results})

    monkeypatch.setenv("TAVILY_API_KEY", "key")
    monkeypatch.setattr(agents.requests, "post", post)
    assert agents.find_sources("Solar")[0] == [{"title": "Solar", "url": "https://solar.com", "text": "Fact"}]
    assert sent["url"].startswith("https://api.tavily.com/") and sent["headers"] == {"Authorization": "Bearer key"}


def test_wikipedia_is_asked_again_when_it_is_busy(monkeypatch):
    page = {"index": 1, "title": "Solar", "fullurl": "https://en.wikipedia.org/wiki/Solar", "extract": "Fact"}
    busy = SimpleNamespace(status_code=429)
    ready = SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"query": {"pages": {"1": page}}})
    answers = [busy, busy, ready]
    monkeypatch.setattr(agents.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(agents.requests, "get", lambda *_, **__: answers.pop(0))
    assert agents.search_wikipedia("Solar")[0]["text"] == "Fact"


def test_results_without_text_or_web_address_are_skipped(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(agents, "search_wikipedia", lambda query: [])
    monkeypatch.setattr(agents, "search_web", lambda query: [
        {"title": "A", "url": "javascript:alert(1)", "text": "x"}, {"title": "B", "url": "https://b.com", "text": None},
    ])
    assert agents.find_sources("Solar") == ([], "")


# --- The page ---

def test_page_shows_and_keeps_the_report(team):
    page = ask_page(AppTest.from_file(APP, default_timeout=30).run())
    assert not page.exception
    for _ in range(2):
        assert "approved draft 1" in page.success[0].value
        assert any("https://example.com/1" in text.value for text in page.markdown)
        page.run()
    assert len(team.writing) == 1


def test_page_says_when_a_report_is_not_approved(team):
    team.reviews = [bad()]
    page = ask_page(AppTest.from_file(APP, default_timeout=30).run())
    assert not page.success
    assert "did not approve" in page.warning[0].value
    assert any("90%" in text.value for text in page.markdown)


@pytest.mark.parametrize("problem, message", [
    (error("bad key", 401), "key was not accepted"),
    (error("model_decommissioned", 400), "not available any more"),
    (error("slow down", 429), "wait a minute"),
    (error("secret detail"), "Something went wrong"),
])
def test_page_explains_errors_without_details(team, problem, message):
    team.fail_at = (1, problem)
    page = ask_page(AppTest.from_file(APP, default_timeout=30).run())
    assert not page.exception
    assert message in page.error[0].value and "secret detail" not in page.error[0].value


def test_page_explains_that_there_are_no_sources(team, monkeypatch):
    monkeypatch.setattr(agents, "search_web", lambda query: [])
    page = ask_page(AppTest.from_file(APP, default_timeout=30).run())
    assert "No sources" in page.error[0].value and not team.writing


def test_page_keeps_a_draft_when_the_check_fails(team):
    team.fail_at = (2, error("slow down", 429))
    page = ask_page(AppTest.from_file(APP, default_timeout=30).run())
    assert "did not approve" in page.warning[0].value
    assert any("did not finish" in text.value for text in page.markdown)


def test_limits(team, monkeypatch):
    monkeypatch.setenv("REPORTS_PER_VISIT", "1")
    page = ask_page(AppTest.from_file(APP, default_timeout=30).run())
    assert "limit for this visit" in ask_page(page).warning[0].value
    monkeypatch.setenv("REPORTS_PER_DAY", "1")
    assert "limit for today" in ask_page(AppTest.from_file(APP, default_timeout=30).run()).warning[0].value
    assert len(team.writing) == 1


def test_missing_key_and_empty_topic(team, monkeypatch):
    page = ask_page(AppTest.from_file(APP, default_timeout=30).run(), "  ")
    assert "enter a topic" in page.warning[0].value
    monkeypatch.setenv("GROQ_API_KEY", "")
    assert "key is missing" in page.run().error[0].value


def test_web_addresses_cannot_break_the_links():
    state = {"approved": True, "drafts": 1, "problems": [], "report": "Fact [1].",
             "sources": [{"title": "A [b]", "url": "https://x.com/a_(b)", "text": "t"}]}
    document = app.make_document(state)
    assert "](https://x.com/a_%28b%29)" in document and "1. [A b]" in document
