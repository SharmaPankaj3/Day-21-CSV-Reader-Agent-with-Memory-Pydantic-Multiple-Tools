# Day 21 – CSV Reader Agent with Memory + Pydantic + Multiple Tools (Hybrid Agent)
# how to create the virtual env:
# # step 1 python -m venv .venv
# # step 2 .venv\Scripts\Activate.ps1
# pip install langchain
# pip install langchain-openai
# pip install langchain-community
# pip install langchain-experimental
# pip install openai
# pip install pydantic
# pip install duckduckgo-search
# pip install pandas
# pip install tabulate

from langchain.agents import Tool, initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory
from langchain_experimental.agents.agent_toolkits.csv.base import create_csv_agent
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from pydantic import BaseModel, Field
from duckduckgo_search import DDGS
import os
import pandas as pd

# API Key Setup
with open(r"D:\desktop\Key_GEN_AI.txt","r") as f:
    os.environ["OPENAI_API_KEY"] = f.read().strip()
# LLM Setup
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# Memory Setup
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# ===  CSV Tool ===

CSV_PATH = r"D:\desktop\ML\Analytics\Pankaj Analytics\ANA DATA\CardioGoodFitness.csv"

class CSVQUERYInput(BaseModel):
    query: str = Field(..., description="Question about the CSV file")

csv_agent = create_csv_agent(
    llm=llm,
    path=CSV_PATH,
    verbose=True,
    allow_dangerous_code=True
)
def query_csv(query: str) -> str:
    return csv_agent.run(query)

csv_tool = Tool(
    name="CSVDataTool",
    func=query_csv,
    description="Answer questions about the provided CSV file"
)

# ===  Web Search Tool ===
class WebSearchInput(BaseModel):
    query: str = Field(...,description="Search query for the web")

search_tool = Tool(
    name="WebSearch",
    func=DuckDuckGoSearchRun().run,
    description="Get information from the internet."
)
# Python tool
from langchain.tools import BaseTool

class PythonREPLTool(BaseTool):
    name: str = "python_repl"
    description: str = "Executes python code"

    def _run(self, query: str) -> str:
        try:
            exec_locals = {}
            exec(query, {}, exec_locals)
            return str(exec_locals) if exec_locals else "Executed successfully."
        except Exception as e:
            return f"Error: {e}"

    async def _arun(self, query: str) -> str:
        raise NotImplementedError("Async not implemented.")

python_repl_tool = PythonREPLTool()
python_tool = Tool(
    name="PythonREPLTool",
    func=python_repl_tool.run,
    description="Get information from the csv."
)
# === Hybrid Agent ===

agent = initialize_agent(
    tools=[csv_tool, search_tool, python_tool],
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True,
    handle_parsing_errors=True
)



# === Demo Interaction ===

if __name__ == "__main__":
    print(agent.invoke({"input": "Hi, I am Pankaj."}))
    print(agent.invoke({"input": "What did I just say?"}))
    print(agent.invoke({"input": "tell me the number of rows and column in the CSV?"}))