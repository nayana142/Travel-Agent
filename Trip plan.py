from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import BaseTool  # to define custom tools.
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv  #to load API keys securely from .env
load_dotenv()
import os
class PythonCalculatorTool(BaseTool):
    name: str = "PythonCalculator"
    description: str = "Evaluate Python math like '2000 + 1500 + 300' to estimate trip cost."

    def _run(self, query: str):  #synchronous function - take mathematical expression as input
        try:
            return str(eval(query))
        except Exception as e:
            return f"Error: {e}"

    async def _arun(self, query: str): # asynchronous function - not implemented
        return self._run(query)


python_tool=PythonCalculatorTool()


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.4,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

# ---------- 2. Tools ----------
wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
tavily_tool = TavilySearchResults(tavily_api_key=os.getenv("TAVILY_API_KEY"))

tools = [wiki_tool, tavily_tool, python_tool]

# ---------- 3. Memory ----------
# ---------- Simple Conversation Memory ----------
# class SimpleMemory:
#     def __init__(self):
#         self.buffer = ""

#     def add(self, user, ai):
#         self.buffer += f"User: {user}\nAI: {ai}\n"

#     def get(self):
#         return self.buffer

class WindowMemory:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.history = []

    def add(self, user, ai):
        self.history.append(f"User: {user}\nAI: {ai}\n")
        if len(self.history) > self.window_size:
            self.history.pop(0)  # Remove oldest

    def get(self):
        return "".join(self.history)  # returns the full recent conversation as a string.


# memory = SimpleMemory()
memory = WindowMemory()

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a trip planner AI. Use tools when needed. Maintain conversation memory.\n"
     "History:\n{history}"),
    ("human", "{input}")
])


# ---------- 4. Create Agent ----------
# ----------------- 6. Build REACT Agent -----------------
react_agent = create_react_agent(
    model=llm,
    tools=tools )

# ---------- Agent Query Function (Memory + Agent Invocation) ----------
def ask_agent(user_input):

    SYSTEM_PROMPT = """
        You are a friendly Tourist Travel Agent.
        
        You MUST remember the user's previous messages, preferences, and details.
        Use chat history to answer follow-up questions.
        
        Rules:
        1. Use tavily_search_results to find 2–3 attractions + 1 restaurant.
        2. Estimate cost for each item (e.g., $20 entry, $30 meal).
        3. ALWAYS calculate total trip cost using PythonCalculator tool.Calculating total cost (mandatory).
        4. Use previously stored user preferences (beaches, temples, food choices, etc).
        """

    final_input = (
        f"Conversation history:\n{memory.get()}\n"
        f"User: {user_input}"
    )

    result = react_agent.invoke({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": final_input}
        ]
    })

    # ---- FIX: Extract clean text ONLY ----
    last_msg = result["messages"][-1].content

    if isinstance(last_msg, list):
        ai_output = " ".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in last_msg
        )
    else:
        ai_output = str(last_msg)

    ai_output = ai_output.strip()

    # save to memory
    memory.add(user_input, ai_output)

    return ai_output

# ---------- TEST ----------
# 7. Interactive Chat Loop
# ===============================
print("🌎 Trip Planner AI — Chat Mode Started. Type 'exit' to quit.\n")

while True:
    user_msg = input("👤 You: ")

    if user_msg.lower() in ["exit", "quit", "bye"]:
        print("🤖 AI: Goodbye! Safe travels ✈️")
        break

    ai_response = ask_agent(user_msg)

    print(f"🤖 AI: {ai_response}")
    print("-----")
    print("📜 CHAT HISTORY SO FAR:")
    print(memory.get())
    print("-----\n")

