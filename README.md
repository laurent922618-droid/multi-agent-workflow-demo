# Multi-Agent AI Workflow — LangGraph + AutoGen

> Orchestrate multiple specialized AI agents to tackle complex tasks: research, coding, review, and deployment — all automated.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-0.2-green) ![AutoGen](https://img.shields.io/badge/AutoGen-0.2-orange) ![GPT-4o](https://img.shields.io/badge/GPT--4o-Agent-red)

## What It Does

A multi-agent system where specialized agents collaborate to complete complex workflows:

- **Researcher Agent**: searches the web, summarizes findings
- **Coder Agent**: writes code based on specs, runs it safely
- **Reviewer Agent**: checks code quality, security, best practices
- **Orchestrator**: decides which agent to call and in what order

## Agent Architecture

```
User Request
     |
     v
[Orchestrator Agent] (GPT-4o)
     |          |
     v          v
[Researcher]  [Coder]  [Reviewer]
     \           |        /
      \          v       /
       ------[Output]----
```

## LangGraph Implementation

```python
# multi_agent.py
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun, PythonREPLTool
from langchain.tools import tool
from typing import TypedDict, Annotated
import operator

llm = ChatOpenAI(model='gpt-4o', temperature=0)

class AgentState(TypedDict):
    task: str
    plan: str
    research: str
    code: str
    review: str
    final_output: str
    messages: Annotated[list, operator.add]

@tool
def web_search(query: str) -> str:
    search = DuckDuckGoSearchRun()
    return search.run(query)

@tool
def run_python(code: str) -> str:
    repl = PythonREPLTool()
    return repl.run(code)

@tool
def read_file(path: str) -> str:
    with open(path) as f:
        return f.read()

# Agent definitions
researcher = create_react_agent(
    llm,
    tools=[web_search],
    system_message='You are a research agent. Search and summarize information accurately.'
)

coder = create_react_agent(
    llm,
    tools=[run_python, read_file],
    system_message='You are an expert Python developer. Write clean, tested, production-ready code.'
)

reviewer = create_react_agent(
    llm,
    tools=[run_python],
    system_message='You are a senior code reviewer. Check for bugs, security issues, and best practices.'
)

def research_node(state: AgentState) -> AgentState:
    result = researcher.invoke({'messages': [('user', f'Research: {state["task"]}')]})
    return {'research': result['messages'][-1].content, 'messages': result['messages']}

def code_node(state: AgentState) -> AgentState:
    prompt = f'Task: {state["task"]}\nResearch: {state["research"]}\nWrite the code:'
    result = coder.invoke({'messages': [('user', prompt)]})
    return {'code': result['messages'][-1].content, 'messages': result['messages']}

def review_node(state: AgentState) -> AgentState:
    prompt = f'Review this code:\n{state["code"]}'
    result = reviewer.invoke({'messages': [('user', prompt)]})
    return {'review': result['messages'][-1].content, 'messages': result['messages']}

def should_revise(state: AgentState) -> str:
    if 'APPROVED' in state['review'].upper():
        return 'finalize'
    return 'revise'

# Build the graph
workflow = StateGraph(AgentState)
workflow.add_node('research', research_node)
workflow.add_node('code', code_node)
workflow.add_node('review', review_node)
workflow.set_entry_point('research')
workflow.add_edge('research', 'code')
workflow.add_edge('code', 'review')
workflow.add_conditional_edges('review', should_revise, {
    'finalize': END,
    'revise': 'code'
})
app = workflow.compile()

# Run a workflow
result = app.invoke({
    'task': 'Build a REST API for user authentication with JWT tokens',
    'messages': []
})
print('Final code:', result['code'][:500])
```

## Quick Start

```bash
pip install langgraph langchain langchain-openai duckduckgo-search

export OPENAI_API_KEY='sk-...'
python multi_agent.py
```

## Use Cases

- Automated code generation from requirements
- Research + report generation pipelines
- Multi-step data processing workflows
- Autonomous bug detection and fixing

---

*Built by [David Ben Adiba](https://www.freelance.de) — AI Engineer | Available immediately*
