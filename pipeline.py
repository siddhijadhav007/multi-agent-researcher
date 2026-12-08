from typing import Callable, Optional
from agents import build_search_agent, build_scrape_agent, writer_chain, critic_chain


ProgressCallback = Optional[Callable[[int, int, str, str], None]]


def _notify(callback: ProgressCallback, step: int, total: int, title: str, detail: str = "") -> None:
    if callback is not None:
        callback(step, total, title, detail)


def run_reserch_pipeline(topic: str, on_progress: ProgressCallback = None) -> dict:
    """Run the 4-stage research pipeline (search, scrape, write, critique)."""
    state = {}
    total_steps = 4

    # Step 1: Build the search agent
    _notify(on_progress, 1, total_steps, "Searching the web", f"Finding recent sources for: {topic}")
    search_agent = build_search_agent()
    search_results = search_agent.invoke({
        "messages": [
            ("user", f"find the most relevant and recent information about : {topic}")
        ]
    })
    state['search_results'] = search_results["messages"][-1].text

    # Step 2: Build the scrape agent
    _notify(on_progress, 2, total_steps, "Scraping top URLs", "Extracting detailed text from relevant search results")
    scrape_agent = build_scrape_agent()
    scrape_results = scrape_agent.invoke({
        "messages": [
            (
                "user",
                f"based on the following search results about '{topic}',"
                f"pick the most relevant URLs and scrape them for detailed information. "
                f"Return the clean text content of each URL, separated by a delimiter.\n\n"
                f"Search Results:\n{state['search_results'][:3000]}"
            )
        ]
    })
    state['scrape_content'] = scrape_results["messages"][-1].text

    # Step 3: Generate the research report using the writer chain
    _notify(on_progress, 3, total_steps, "Drafting research report", "Synthesizing search results and scraped content")
    research_combined = (
        f"Search Results:\n{state['search_results']}\n\n"
        f"Scraped Content:\n{state['scrape_content']}"
    )
    state['research_combined'] = research_combined

    state['report'] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })

    # Step 4: Critique the generated report using the critic chain
    _notify(on_progress, 4, total_steps, "Critiquing report", "Evaluating accuracy, completeness, and sources")
    state['feedback'] = critic_chain.invoke({
        "topic": topic,
        "report": state['report']
    })

    return state


run_research_pipeline = run_reserch_pipeline


def revise_research_report(
    topic: str,
    research_combined: str,
    previous_report: str,
    feedback: str,
    on_progress: ProgressCallback = None,
) -> dict:
    """Revise an existing report using critic feedback and re-evaluate it."""
    total_steps = 2
    _notify(on_progress, 1, total_steps, "Revising research report", "Applying critic feedback to improve draft")
    revision_input = (
        f"{research_combined}\n\n"
        f"Previous Report Draft:\n{previous_report}\n\n"
        f"Critic Feedback to Address:\n{feedback}"
    )
    revised_report = writer_chain.invoke({
        "topic": topic,
        "research": revision_input,
    })

    _notify(on_progress, 2, total_steps, "Re-evaluating revised report", "Running critic check on updated draft")
    revised_feedback = critic_chain.invoke({
        "topic": topic,
        "report": revised_report,
    })

    return {
        "report": revised_report,
        "feedback": revised_feedback,
    }

if __name__ == "__main__":
    topic = input("Enter the research topic: ")
    result = run_reserch_pipeline(topic)

    print("\n===== RESEARCH REPORT =====\n")
    print(result["report"])

    print("\n===== CRITIC FEEDBACK =====\n")
    print(result["feedback"])
    