from dotenv import load_dotenv
from typing import Annotated, List
from langgraph.graph import StateGraph, START, END, state
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from prompts import (
    get_reddit_analysis_messages,
    get_google_analysis_messages,
    get_bing_analysis_messages,
    get_reddit_url_analysis_messages,
    get_synthesis_messages
)
from web_operations import serp_search, reddit_search_api, reddit_post_retrieval

load_dotenv()

llm = init_chat_model(
    "gpt-4o"
)

class State(TypedDict):
    messages: Annotated[List, add_messages]
    user_question: str | None
    google_results: str | None
    bing_results: str | None
    reddit_results: str | None
    selected_reddit_urls: list[str] | None
    reddit_post_data: list | None
    google_analysis: str | None
    bing_analysis: str | None
    reddit_analysis: str | None
    final_answer: str | None

class RedditUrlAnalysis(BaseModel):
    selected_urls: List[str] = Field(description="List of Reddit URLs that contain valuable information for answering the user's question")


def google_search_agent(state: State):
    user_question = state.get("user_question", "")
    print(f"Searching Google for {user_question}")
    google_results = serp_search(user_question, engine="google")
    return {"google_results": google_results}


def bing_search_agent(state: State):
    user_question = state.get("user_question", "")
    print(f"Searching Bing for {user_question}")
    bing_results = serp_search(user_question, engine="bing")
    return {"bing_results": bing_results}

def reddit_search_agent(state: State):
    user_question = state.get("user_question", "")
    print(f"Searching Reddit for {user_question}")
    reddit_results = reddit_search_api(user_question)
    return {"reddit_results": reddit_results}

def analyze_reddit_post(state: State):
    user_question = state.get("user_question", "")
    reddit_results = state.get("reddit_results", "")
    if not reddit_results:
        return {"selected_reddit_urls": []}

    structured_llm = llm.with_structured_output(RedditUrlAnalysis)

    messages = get_reddit_url_analysis_messages(user_question, reddit_results)
    try:
        analysis = structured_llm.invoke(messages)
        selected_urls = analysis.selected_urls

        for i, url in enumerate(selected_urls):
            print(f"{i}: {url}")

    except Exception as e:
        print(e)
        selected_urls=[]

    return {"selected_reddit_urls": selected_urls}

def retrieve_reddit_posts(state: State):

    selected_urls = state.get("selected_urls", [])

    if not selected_urls:
        return {"reddit_post_data": []}

    reddit_post_data = reddit_post_retrieval(selected_urls)
    if reddit_post_data:
        print(f"Successfully found {len(reddit_post_data)} posts")
    else:
        print("Failed to fetch the posts")

    return {"reddit_post_data": reddit_post_data}

def analyze_google_results(state: State):

    print("Analyzing the google results..")
    user_question = state.get("user_question", "")
    google_results = state.get("google_results", "")

    messages = get_google_analysis_messages(user_question, google_results)
    reply = llm.invoke(messages)
    return {"google_analysis": reply.content}

def analyze_bing_results(state: State):

    print("Analyzing the bing results..")
    user_question = state.get("user_question", "")
    bing_results = state.get("bing_results", "")

    messages = get_bing_analysis_messages(user_question, bing_results)
    reply = llm.invoke(messages)
    return {"bing_analysis": reply.content}

def analyze_reddit_results(state: State):

    print("Analyzing the reddit results..")
    user_question = state.get("user_question", "")
    reddit_results = state.get("reddit_results", "")
    reddit_post_data = state.get("reddit_post_data", "")

    messages = get_reddit_analysis_messages(user_question, reddit_results, reddit_post_data)
    reply = llm.invoke(messages)
    return {"reddit_analysis": reply.content}


def synthesize_results(state: State):

    print("Combine all results togethers")
    user_question = state.get("user_question", "")
    reddit_analysis = state.get("reddit_analysis", "")
    google_analysis = state.get("google_analysis", "")
    bing_analysis = state.get("bing_analysis", "")

    messages = get_synthesis_messages(
        user_question, google_analysis, bing_analysis, reddit_analysis
    )
    reply = llm.invoke(messages)
    return {"final_answer": reply.content}


graph_builder = StateGraph(State)

graph_builder.add_node("google_search", google_search_agent)
graph_builder.add_node("bing_search", bing_search_agent)
graph_builder.add_node("reddit_search", reddit_search_agent)
graph_builder.add_node("analyze_reddit_posts", analyze_reddit_post)
graph_builder.add_node("retrieve_reddit_posts", retrieve_reddit_posts)
graph_builder.add_node("analyze_google_results", analyze_google_results)
graph_builder.add_node("analyze_bing_results", analyze_bing_results)
graph_builder.add_node("analyze_reddit_results", analyze_reddit_results)
graph_builder.add_node("synthesize_results", synthesize_results)

graph_builder.add_edge(START, "google_search")
graph_builder.add_edge(START, "bing_search")
graph_builder.add_edge(START, "reddit_search")

graph_builder.add_edge("google_search", "analyze_reddit_posts")
graph_builder.add_edge("bing_search", "analyze_reddit_posts")
graph_builder.add_edge("reddit_search", "analyze_reddit_posts")

graph_builder.add_edge("analyze_reddit_posts", "retrieve_reddit_posts")

graph_builder.add_edge("retrieve_reddit_posts", "analyze_google_results")
graph_builder.add_edge("retrieve_reddit_posts", "analyze_bing_results")
graph_builder.add_edge("retrieve_reddit_posts", "analyze_reddit_results")

graph_builder.add_edge("analyze_google_results", "synthesize_results")
graph_builder.add_edge("analyze_bing_results", "synthesize_results")
graph_builder.add_edge("analyze_reddit_results", "synthesize_results")

graph_builder.add_edge("synthesize_results", END)

graph = graph_builder.compile()



def main():
    print("Multi Source Research Agent")

    while True:
        user_input = input("Ask me anything: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        state = {
            "messages": [
                {
                    "role": "user",
                    "content": user_input
                }
            ],
            "user_question": user_input,
            "google_results": None,
            "bing_results": None,
            "reddit_results": None,
            "selected_reddis_results": None,
            "reddit_post_data": None,
            "google_analysis": None,
            "bing_analysis": None,
            "reddit_analysis": None,
            "final_answer": None,
        }

        print("Starting parallel runs")
        final_state = graph.invoke(state)

        if final_state.get("final_answer"):
            print(f"Final Answer: \n{final_state['final_answer']}\n")



if __name__ == "__main__":
    main()
