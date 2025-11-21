import streamlit as st
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import BaseTool
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate



class PythonCalculatorTool(BaseTool):
    name: str = "PythonCalculator"
    description: str = "Evaluate Python math like '2000 + 1500 + 300' to estimate trip cost."

    def _run(self, query: str):
        try:
            return str(eval(query))
        except Exception as e:
            return f"Error: {e}"

    async def _arun(self, query: str):
        return self._run(query)

python_tool = PythonCalculatorTool()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.4,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
tavily_tool = TavilySearchResults(tavily_api_key=os.getenv("TAVILY_API_KEY"))

tools = [wiki_tool, tavily_tool, python_tool]

class WindowMemory:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.history = []

    def add(self, user, ai):
        self.history.append(f"User: {user}\nAI: {ai}\n")
        if len(self.history) > self.window_size:
            self.history.pop(0)

    def get(self):
        return "".join(self.history)

if "memory" not in st.session_state:
    st.session_state.memory = WindowMemory()

if "react_agent" not in st.session_state:
    st.session_state.react_agent = create_react_agent(
        model=llm,
        tools=tools
    )

if "input" not in st.session_state:
    st.session_state.input = ""

SYSTEM_PROMPT = """
You are a friendly Tourist Travel Agent.

You MUST remember the user's previous messages, preferences, and details.
Use chat history to answer follow-up questions.

Rules:
1. Use tavily_search_results to find 2–3 attractions + 1 restaurant.
2. Estimate cost for each item (e.g., $20 entry, $30 meal).
3. ALWAYS calculate total trip cost using PythonCalculator tool. Calculating total cost (mandatory).
4. Use previously stored user preferences (beaches, temples, food choices, etc).
"""


def ask_agent(user_input):
    final_input = (
        f"Conversation history:\n{st.session_state.memory.get()}\n"
        f"User: {user_input}"
    )

    result = st.session_state.react_agent.invoke({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": final_input}
        ]
    })

    last_msg = result["messages"][-1].content

    if isinstance(last_msg, list):
        ai_output = " ".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in last_msg
        )
    else:
        ai_output = str(last_msg)

    ai_output = ai_output.strip()

    st.session_state.memory.add(user_input, ai_output)

    return ai_output


def clear_input():
    st.session_state.input = ""

# st.title("🌎 VoyageVista ✈️")
st.markdown(
    """
    <h1 style='text-align: center;'>
        🌎 VoyageVista ✈️
    </h1>
    """,
    unsafe_allow_html=True
)


user_input = st.text_input(label="", key="input",  placeholder="Ask your travel question here:")

# col1, col2 = st.columns([1,1])
col_empty1,col_empty2,col1,col2 = st.columns([1,1,1,1])


with col1:
    send_clicked = st.button("Generate Plan",use_container_width=False)

with col2:
    clear_clicked = st.button("Clear Output", on_click=clear_input,use_container_width=False)

if send_clicked and user_input.strip():
    if user_input.strip().lower() in ["exit", "quit", "bye"]:
        st.write("🤖 AI: Goodbye! Safe travels ✈️")
        st.session_state.memory = WindowMemory()
    else:
        with st.spinner("Planning your trip..."):
            response = ask_agent(user_input)
        st.write(f"👤 You: {user_input}")
        st.write(f"🤖 AI: {response}")
       

