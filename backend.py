import os
import certifi
from click import prompt
from dotenv import load_dotenv

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import uuid
import operator

import psycopg
from psycopg.rows import dict_row
from typing import Annotated,TypedDict, List
from langgraph.graph import StateGraph,START,END
from langchain_core.messages import(
    AnyMessage,
    HumanMessage,AIMessage,SystemMessage
)
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_groq import ChatGroq
from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights

def get_database_url():
    database_url=os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("Database url not found .Please add your Render external database Url")

    if "sslmode" not in database_url:
        seperator="?" if "?" not in database_url else "&"
        database_url=f"{database_url}{seperator}sslmode=require"
    return database_url

GROQ_API_KEY=os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Please add your Groq API key to the environment variables.")
# =========================
# LLM
# =========================

llm=ChatGroq(   
     model="openai/gpt-oss-120b",
     api_key=GROQ_API_KEY)

# =========================
# STATE
# =========================
class TravelAgent(TypedDict):
    messages:Annotated[List[AnyMessage],operator.add]
    user_query:str
    flight_results:str
    hotel_results:str
    itinerary:str
    llm_call:int
# =========================
# Flight Agent
# =========================
def flight_agent(state: TravelAgent):
    query=state["user_query"]
    flight_data=search_flights(query)
    return {
        "flight_results":flight_data,
        "AIMessage":AIMessage(content=f"Flight Results Fetched Succesfully"),
        "llm_calls":state.get("llm_calls",0)+1
    }
# =========================
# Hotel Agent
# =========================
def hotel_agent(state:TravelAgent):
    query=state["user_query"]
    hotel_data=tavily_search(query)
    return {
        "hotel_results":hotel_data,
        "AIMessage":AIMessage(content=f"Hotel Results Fetched Succesfully"),
        "llm_calls":state.get("llm_calls",0)+1
    }
# =========================
# Itinerary Agent
# =========================
def itinerary_agent(state:TravelAgent):
    prompt=f"""
    Create a complete travel itinerary.

    User Query:
    {state['user_query']}

    Flight Results:
    {state['flight_results']}

    Hotel Results:
    {state['hotel_results']}

    Make the itinerary practical, budget-aware, and easy to follow.
    """
    response=llm.invoke([
        SystemMessage(content="You are an expert travel planner."),
        HumanMessage(content=prompt)
    ])
    return{
        "itinerary":response.content,
        "messages":[response],
        "llm_calls":state.get("llm_calls",0)+1
    }
def final_agent(state: TravelAgent):
    final_prompt = f"""
Generate the final travel response for the user.

User Request:
{state['user_query']}

Travel Plan (including the relevant flight and hotel details):
{state['itinerary']}

Format the final answer beautifully using these sections:

1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Day-by-Day Itinerary
5. Estimated Budget
6. Final Recommendations

Important:
- Be clear and practical.
- Mention that live flight API may not provide ticket prices if pricing is unavailable.
- Keep the response useful for real travel planning.
"""

    response = llm.invoke([
        SystemMessage(content="You are a professional AI travel booking assistant."),
        HumanMessage(content=final_prompt)
    ])

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }

# =========================
# Build Graph
# =========================
graph=StateGraph(TravelAgent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)

# =========================
# PostgreSQL Checkpointer
# =========================
DATABASE_URL=get_database_url()
_conn = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    row_factory=dict_row
)
checkpointer=PostgresSaver(_conn)
checkpointer.setup()
travel_graph = graph.compile(checkpointer=checkpointer)

# =========================
# Function for FastAPI
# =========================
def run_travel_agent(user_query:str,thread_id:str| None = None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }
    result = travel_graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_query)
            ],
            "user_query": user_query,
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "llm_calls": 0
        },
        config=config
    )

    final_answer = result["messages"][-1].content

    return {
        "thread_id": thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }
