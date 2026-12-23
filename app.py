"""Self-Healing Multi-Agent System. Run with: streamlit run app.py"""
import os
import re
import threading
from datetime import datetime, timezone

import streamlit as st
from dotenv import load_dotenv

from agents import MAX_DRAFTS, NoSourcesError, cited_numbers, run_team

MAX_TOPIC_LENGTH = 300
AGENT_MAP = """
digraph {
    rankdir=LR; node [shape=box, style="filled,rounded", fillcolor="#E8F5E9", color="#2e7d32"];
    Researcher -> Analyst [label="sources"];
    Analyst -> Critic [label="draft"];
    Critic -> Analyst [label="problems"];
    Critic -> Researcher [label="missing facts"];
    Critic -> Report [label="approved"];
}
"""


def get_limit(name, default):
    try:
        return max(0, int(os.environ.get(name, default)))
    except ValueError:
        return default


class DailyLimit:
    """Counts the reports of all visitors. It starts again each day (UTC) and when the app restarts."""

    def __init__(self):
        self.lock = threading.Lock()
        self.day, self.used = None, 0

    def take(self, limit):
        with self.lock:
            today = datetime.now(timezone.utc).date()
            if self.day != today:
                self.day, self.used = today, 0
            if self.used >= limit:
                return False
            self.used += 1
            return True


@st.cache_resource
def daily_limit():
    return DailyLimit()


def friendly_error(error):
    """Explains a problem without showing technical details to visitors."""
    if isinstance(error, NoSourcesError):
        return "No sources were found for this topic. Try other words, or try again in a few minutes."
    status = getattr(error, "status_code", None)
    text = str(error)
    if status == 401:
        return "The Groq API key was not accepted. The owner of this page needs to check it."
    if "model_decommissioned" in text or "model_not_found" in text:
        return "The AI model is not available any more. The owner of this page can choose another one with GROQ_MODEL."
    if status in (413, 429):
        return "The AI service is busy or its free limit is used up. Please wait a minute and try again."
    return "Something went wrong while writing the report. Please try again."


def link_citations(report, sources):
    """Makes [1] a link to source 1."""
    def link(match):
        number = int(match[1])
        return f"[\\[{number}\\]]({safe_url(sources[number - 1]['url'])})" if 1 <= number <= len(sources) else match[0]

    return re.sub(r"\[(\d+)\](?!\()", link, report)


def safe_url(url):
    return re.sub(r"[()<>\s]", lambda match: f"%{ord(match[0]):02X}", url)


def plain_title(title):
    return re.sub(r"[\[\]\s]+", " ", title).strip()


def make_document(state):
    """The report as Markdown: status, text and sources."""
    if state["approved"]:
        status = f"Approved by the AI critic after {state['drafts']} draft(s)."
    else:
        status = "Not approved by the AI critic. Open problems:\n" + "\n".join(f"- {p}" for p in state["problems"])
    cited = cited_numbers(state["report"])
    sources = "\n".join(
        f"{number}. [{plain_title(source['title'])}]({safe_url(source['url'])})"
        for number, source in enumerate(state["sources"], 1)
        if number in cited
    )
    return f"{link_citations(state['report'], state['sources'])}\n\n## Sources\n\n{sources or 'None'}\n\n---\n\n{status}\n"


def work(topic):
    """Runs the agents and shows each step. Keeps the result, so that it stays after a click."""
    st.session_state.result = None
    state, error = None, None
    with st.status("The agents are working. This can take a few minutes.", expanded=True) as status:
        shown = 0
        try:
            for state in run_team(topic):
                for log in state["logs"][shown:]:
                    st.write(log)
                shown = len(state["logs"])
        except Exception as problem:
            print(f"Report failed: {type(problem).__name__}: {problem}")
            error = friendly_error(problem)

        if error and not (state and state["report"]):
            status.update(label="No report this time", state="error")
            st.session_state.error = error
            return
        if error:
            # A draft exists, but the work stopped before it was approved
            problems = state["problems"] or ["The check of this draft did not finish."]
            state = {**state, "approved": False, "problems": problems}
        status.update(label="Finished", state="complete", expanded=False)
    st.session_state.result = state


def show_result(state):
    if state["approved"]:
        st.success(f"The critic approved draft {state['drafts']}. AI can still be wrong, so check important facts in the sources.")
    else:
        with st.container(border=True):
            st.warning(f"The critic did not approve this report. It had {state['drafts']} of {MAX_DRAFTS} drafts. Read it with care.")
            for problem in state["problems"]:
                st.markdown("- " + problem.replace("$", "\\$"))
    document = make_document(state)
    st.markdown(document.rsplit("\n\n---\n\n", 1)[0].replace("$", "\\$"))
    st.download_button("Download the report", document, file_name="report.md", mime="text/markdown", on_click="ignore")


def main():
    load_dotenv()
    st.set_page_config(page_title="Self-Healing Multi-Agent System", page_icon="🛡️", layout="wide")
    st.title("🛡️ Self-Healing Multi-Agent System")
    st.caption("By Sana Nasir. One agent writes a report from web sources, another checks it and sends it back when something is wrong.")

    if not os.environ.get("GROQ_API_KEY"):
        st.error("The Groq API key is missing. Add GROQ_API_KEY to the .env file or to the app's secrets.")
        st.stop()

    left, right = st.columns([1, 2], gap="large")
    with left:
        with st.form("topic_form"):
            topic = st.text_input(
                "What should the report be about?",
                placeholder="Cybersecurity risks for online banks",
                max_chars=MAX_TOPIC_LENGTH,
            ).strip()
            start = st.form_submit_button("Write the report", type="primary")
        st.caption("Your topic is sent to Groq and to search services, so don't enter private information.")
        with st.expander("How the agents work together"):
            st.graphviz_chart(AGENT_MAP)

    with right:
        if start:
            st.session_state.error = None
            used = st.session_state.get("used", 0)
            if not topic:
                st.warning("Please enter a topic first.")
            elif used >= get_limit("REPORTS_PER_VISIT", 3):
                st.warning("You have reached the limit for this visit. Thank you for trying it.")
            elif not daily_limit().take(get_limit("REPORTS_PER_DAY", 10)):
                st.warning("The limit for today is reached. Please come back tomorrow.")
            else:
                st.session_state.used = used + 1
                work(topic)
        if st.session_state.get("error"):
            st.error(st.session_state.error)
        elif st.session_state.get("result"):
            show_result(st.session_state.result)
        elif not start:
            st.info("Enter a topic to start.")


if __name__ == "__main__":
    main()
