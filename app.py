import os
import tempfile
import uuid
import streamlit as st
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command

from backend import (
    chatbot,
    get_all_thread,
    ingest_rag_document,
)

st.set_page_config(page_title="Agentic AI Chatbot", page_icon="🤖", layout="centered")

# Minimal custom CSS for the dark, clean HITL approval card
st.markdown(
    """
    <style>
    .hitl-card {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.10), rgba(17, 24, 39, 0.85));
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-left: 4px solid #f59e0b;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .hitl-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #fbbf24;
        background: rgba(245, 158, 11, 0.16);
        padding: 3px 9px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .hitl-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #f9fafb;
        margin: 0 0 6px 0;
    }
    .hitl-body {
        font-size: 0.94rem;
        color: #d1d5db;
        margin: 0;
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Agentic AI Assistant")


def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id: str):
    """Fetch saved messages for a thread from LangGraph's checkpointer."""
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", [])
    temp_history = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            continue  # Skip raw tool output in chat history
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        content = msg.text if getattr(msg, "text", None) else msg.content
        if isinstance(content, list):
            content = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        if content:
            temp_history.append({"role": role, "content": content})
    return temp_history


def get_pending_interrupt(thread_id: str):
    """Check if the active thread is paused on a LangGraph HITL interrupt."""
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    if getattr(state, "interrupts", None):
        return state.interrupts[0].value
    for task in getattr(state, "tasks", ()) or ():
        if getattr(task, "interrupts", None):
            return task.interrupts[0].value
    return None


def reset_chat():
    new_id = generate_thread_id()
    st.session_state["thread_id"] = new_id
    add_thread(new_id)
    st.session_state["message_history"] = []


def stream_text(graph_input, config: dict, status_holder: dict):
    """Stream tokens and show a live progress box when any tool is called."""
    for chunk, metadata in chatbot.stream(
        graph_input,
        config=config,
        stream_mode="messages",
    ):
        # Detect when a tool executes and returns data
        if isinstance(chunk, ToolMessage):
            tool_name = getattr(chunk, "name", None) or "tool"
            if status_holder["box"] is None:
                status_holder["box"] = st.status(
                    f"Using `{tool_name}`...", expanded=True
                )
            else:
                status_holder["box"].update(
                    label=f"Using `{tool_name}`...", state="running", expanded=True
                )
            status_holder["box"].write(f"Finished `{tool_name}`")

        # Stream only the AI's text tokens
        elif isinstance(chunk, AIMessageChunk):
            if getattr(chunk, "text", None):
                yield chunk.text
            elif isinstance(chunk.content, list):
                for block in chunk.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        yield block.get("text", "")
            elif isinstance(chunk.content, str) and chunk.content:
                yield chunk.content


def run_agent(graph_input):
    """Invoke/stream the graph and save the assistant's reply if completed."""
    config = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_trace",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}
        ai_response = st.write_stream(
            stream_text(graph_input, config, status_holder)
        )
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="Tool finished", state="complete", expanded=False
            )

    if ai_response:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_response}
        )


# 1. Initialize session state
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_thread()

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()
    add_thread(st.session_state["thread_id"])

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# 2. Sidebar with New Chat + clickable thread history
with st.sidebar:
    st.header("Session Controls")
    if st.button("New Chat", use_container_width=True):
        reset_chat()
        st.rerun()

    st.subheader("My Conversations")
    for tid in reversed(st.session_state["chat_threads"]):
        label = (
            f"Active: {tid[:8]}..."
            if tid == st.session_state["thread_id"]
            else f"Chat {tid[:8]}..."
        )
        if st.button(label, key=f"btn_{tid}", use_container_width=True):
            st.session_state["thread_id"] = tid
            st.session_state["message_history"] = load_conversation(tid)
            st.rerun()


# 3. Render existing conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# 4. Check for pending HITL approval on the active thread
pending_prompt = get_pending_interrupt(st.session_state["thread_id"])
is_pending = pending_prompt is not None

if is_pending:
    with st.chat_message("assistant"):
        st.markdown(
            f"""
            <div class="hitl-card">
                <div class="hitl-badge">Approval Required</div>
                <div class="hitl-title">Confirm Sensitive Action</div>
                <p class="hitl-body">{pending_prompt}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        with col1:
            if st.button(
                "Approve",
                type="primary",
                use_container_width=True,
                key="hitl_approve",
            ):
                run_agent(Command(resume="yes"))
                st.rerun()
        with col2:
            if st.button(
                "Decline",
                type="secondary",
                use_container_width=True,
                key="hitl_decline",
            ):
                run_agent(Command(resume="no"))
                st.rerun()


# 5. Keep chat input always visible, just disabled ("untappable") while approval is pending
prompt = st.chat_input(
    "Approve or decline the action above to continue..."
    if is_pending
    else "Ask anything or attach a PDF...",
    accept_file=True,
    file_type=["pdf"],
    disabled=is_pending,
)

if prompt and not is_pending:
    user_text = prompt.text or ""
    uploaded_files = prompt.files or []

    # Auto-index attached PDF silently before running the agent
    if uploaded_files:
        uploaded_file = uploaded_files[0]
        temp_path = None
        with st.spinner(f"Reading `{uploaded_file.name}`..."):
            try:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".pdf"
                ) as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    temp_path = tmp_file.name

                ingest_rag_document(temp_path)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        # If the user sent only a PDF with no text, give a sensible default prompt
        if not user_text.strip():
            user_text = f"Summarize the attached PDF ({uploaded_file.name})."

    # Display and store user message
    display_text = (
        f"📎 **{uploaded_files[0].name}**\n\n{user_text}"
        if uploaded_files
        else user_text
    )
    st.session_state["message_history"].append(
        {"role": "user", "content": display_text}
    )
    with st.chat_message("user"):
        st.markdown(display_text)

    # Run graph and rerun immediately if it paused on an HITL interrupt
    run_agent({"messages": [HumanMessage(content=user_text)]})
    if get_pending_interrupt(st.session_state["thread_id"]) is not None:
        st.rerun()