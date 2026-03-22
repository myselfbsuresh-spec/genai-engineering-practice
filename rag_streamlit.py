import streamlit as st
from dotenv import load_dotenv
load_dotenv()
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent


def retrieve_context(query: str):
  """Search for info related to speak sites"""
  try:
      embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
      vector_store = Chroma(
                collection_name="speak_sites_info",
                embedding_function=embeddings,
                persist_directory="./chroma_speak_sites",
            )

      retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

      results = retriever.invoke(query)

      content = "\n".join([doc.page_content for doc in results])
      if not content:
          return f"No information found for '{query}'."

      return content
  except Exception as e:
      print(f"Error in retrieve_context: {e}")
      return f"Error retrieving information for '{query}'. Please try again."


# Streamlit UI
st.set_page_config(page_title="SpeakSites RAG Assistant", layout="wide")
st.title("🎤 SpeakSites RAG Assistant")
st.markdown("Ask questions about SpeakSites using RAG (Retrieval-Augmented Generation)")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize LLM and agent
@st.cache_resource
def get_agent():
    llm = init_chat_model("gpt-4o", model_provider="openai")
    agent_executor = create_agent(llm, [retrieve_context])
    return agent_executor

agent_executor = get_agent()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_input = st.chat_input("Ask a question about SpeakSites...")

if user_input:
    # Add user message to session state
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)
    
    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            for event in agent_executor.stream(
                {"messages": [{"role": "user", "content": user_input}]},
                stream_mode="values"
            ):
                last_message = event["messages"][-1]
                if hasattr(last_message, 'content'):
                    full_response = last_message.content
                    message_placeholder.markdown(full_response)
        except Exception as e:
            full_response = f"Error: {str(e)}"
            message_placeholder.markdown(full_response)
        
        # Add assistant response to session state
        st.session_state.messages.append({"role": "assistant", "content": full_response})
