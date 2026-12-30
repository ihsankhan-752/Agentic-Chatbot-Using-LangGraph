

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import requests
import math


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langgraph.types import interrupt, Command


load_dotenv()


# LLM Initialization
llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite", streaming = True)


# Embidding Model
embedding = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-001"
)

# ingest RAG document
def ingest_rag_document(file_path):
    DB_PATH = "faise_db"
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    chunks = splitter.split_documents(docs)
    vector_store = FAISS.from_documents(chunks, embedding)
    vector_store.save_local(DB_PATH)

def get_retriever():
    DB_PATH = "faise_db"
    vector_store = FAISS.load_local(
        folder_path= DB_PATH,
        embeddings=embedding,
        allow_dangerous_deserialization=True
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    return retriever


# Tools 
search_tool = TavilySearch(max_result=5, topic="general", search_depth="advanced")


@tool
def rag_tool(query: str) -> str:
    """Retrieve relevant information from the uploaded PDF document.
    Use this tool whenever the user asks a question about the document's content.
    """

    retriever = get_retriever()
    docs = retriever.invoke(query)

    if not docs:
        return "No relevant information found in the document."

    formatted_chunks = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", "N/A")
        formatted_chunks.append(f"[Chunk {i} | Page {page}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_chunks)


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculation.
    Input should be a valid math expression.
    Example: 2 + 2, math.sqrt(16)
    """
    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
        }
        result = eval(expression, {"__builtin__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"Calculation Error: {str(e)}"


@tool 
def get_stock_price(symbol: str)-> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with Api key in the URL
    """
    url = f"https://alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=CG6EUEZREBFQ6DOQ"
    result = requests.get(url)
    return result.json()



@tool
def purchase_stock(symbol: str, quantity: int)->dict:
    """
    Simulate purchasing a given quantity of a stock symbol

    HUMAN-IN-THE-LOOP:
    Before Confirming the purchase, this tool will interrupt
    and wait for human decision("yes" / anything else)
    """

    decision = interrupt(f"Approve Buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
          return {
                "status": "success",
                "message": f"Purchase order placed for {quantity} shares of {symbol}.",
                "symbol": symbol,
                "quantity": quantity,
            }
    else:
          return {
                "status": "cancelled",
                "message": f"Purchase order placed for {quantity} shares of {symbol} was declined by Human",
                "symbol": symbol,
                "quantity": quantity,
            }

  
# Tool Binding
tools = [search_tool, calculator, get_stock_price, rag_tool, purchase_stock]

llm_with_tools = llm.bind_tools(tools)

# State
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


#  Define the Chat Node
from langchain_core.messages import SystemMessage


# Define the Chat Node
def chat_node(state: ChatState):
    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"
            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `search_tool` for current events, recent information, or information "
            "that requires an internet search.\n"
            "- Use `calculator` for mathematical calculations. Do not calculate complex "
            "expressions manually when the calculator is available.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `get_current_weather` when the user asks about current weather for a location.\n\n"
            "- Use `purchase_stock` when the user explicitly asks to buy or purchase shares of a stock.\n\n"
            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
            "After receiving a tool result, provide a clear and helpful final answer."
        )
    )

    messages = [
        system_message,
        *state["messages"],
    ]

    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# Tool Node
tool_node = ToolNode(tools)


# Checkpointer - Persistant Memory
conn = sqlite3.connect(database="chatbot.db", check_same_thread = False)
checkpoint = SqliteSaver(conn)


# Graph
graph = StateGraph(ChatState)

# Adding Nodes
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

# Add Edges
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

# Compile
chatbot = graph.compile(checkpointer=checkpoint)


# Helper Function for Streamlit FrontEnd
def get_all_thread():
    all_threads = set()
    for ckpt in checkpoint.list(None):
        all_threads.add(ckpt.config['configurable']['thread_id'])
    
    return list(all_threads)




