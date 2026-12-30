# 🤖 Agentic AI Chatbot (LangGraph + RAG + HITL)

A stateful agentic chatbot built with **LangGraph**, **Gemini**, **FAISS**, **SQLite**, and **Streamlit**—featuring tool calling, PDF RAG, persistent threads, and Human-in-the-Loop approvals.

🌐 **Live Demo:** [agentic-chatbot-using-langgraph-cux0.onrender.com](https://agentic-chatbot-using-langgraph-cux0.onrender.com/)

- **Stack:** Python · LangGraph · LangChain · Gemini · FAISS · SQLite · Tavily · Streamlit
- **Tools:** PDF Q&A (`rag_tool`), Web Search (`search_tool`), Calculator, Live Stock Quotes, and Simulated Stock Purchase (gated by **HITL Approve/Decline**)
- **Run Locally:**
  ```bash
  pip install -r requirements.txt
  streamlit run app.py
