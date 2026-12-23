# 🛡️ Self-Healing Multi-Agent System

Three AI agents write a short report on any topic. When the checker finds a problem, the report goes back and is improved, up to 3 drafts.

**[Try the live demo](https://self-healing-ai-agent-x2wk4mcvnrboil3ug7qbtq.streamlit.app/)**. It sleeps when nobody uses it, so the first visit can take a minute.

## How it works

```mermaid
graph LR
    A[Topic] --> B[Researcher]
    B -- sources --> C[Analyst]
    C -- draft --> D{Critic}
    D -- problems --> C
    D -- missing facts --> B
    D -- approved, or 3 drafts --> E[Report]
```

- **Researcher:** searches the web and collects up to 9 sources. If one search service fails, it tries the next.
- **Analyst:** writes the report from those sources only and puts a source number after each fact.
- **Critic:** compares the report with the sources and lists what is wrong or missing. It can also ask for a new search.
- **Citation check:** plain code, without AI, checks that the report cites sources and that those sources exist.

The page shows each step, links every source and says clearly when a report was not approved. The report can be downloaded as a Markdown file.

Built with LangGraph, Groq (`openai/gpt-oss-120b`) and Streamlit.

## Run it

You need Python 3.11 or newer and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/sadsunsuf-lgtm/self-healing-ai-agent.git
cd self-healing-ai-agent
python -m venv venv
venv\Scripts\activate        # Mac or Linux: source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, add your key and start the app:

```bash
streamlit run app.py
```

## Settings

Put these in `.env`, or in the app's Secrets on Streamlit Cloud.

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | none | Needed. The AI model runs on Groq |
| `TAVILY_API_KEY` | none | Optional. Makes the web search more reliable, with a key from [Tavily](https://tavily.com) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | The AI model. Groq retires models from time to time, see [its list](https://console.groq.com/docs/models) |
| `REPORTS_PER_VISIT` | 3 | Reports for one visitor in one visit |
| `REPORTS_PER_DAY` | 10 | Reports for all visitors together in a day |

The limits protect the Groq account on a public page. They start again when the app restarts.

## Limits

- Without a Tavily key, the app uses free search services, and Wikipedia if they fail. These often refuse requests from cloud servers. When none of them answers, the app says so and writes nothing.
- The critic is an AI too, so an approved report can still have mistakes. Check important facts in the linked sources.
- A free Groq account has a limit per minute, so a report with 3 drafts can take a few minutes.

## Test

```bash
pip install pytest
pytest
```

The tests use stand-ins for the search and the AI, so they need no key.

## Files

- `agents.py`: the search, the three agents and the order in which they work.
- `app.py`: the web page.
- `test_app.py`: the tests.
