from click import prompt
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
import os
from dotenv import load_dotenv
load_dotenv()

# model setup
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)

#agent 1
def build_search_agent():
    return create_agent(
        model= model,
        tools = [web_search] 
    )

# agent 2
def build_scrape_agent():
    return create_agent(
        model= model,
        tools = [scrape_url] 
    )

# writer chain
Writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """you are an expert researcher and writer, you will be given a topic to research and write a detailed report on it. You have access to the following tools: web_search, scrape_url. Use them wisely to gather information and write a comprehensive report."""
    ),
    (
        "human",
        """
        Research Topic: {topic}

        Research Gathered : {research}

        Conduct thorough research and generate a comprehensive,
        factually accurate, and well-structured report.

        Follow the output structure below:

        1. Title - Clear and relevant to the research topic.
        2. Executive Summary - Brief overview of the research.
        3. Introduction - Background and context of the topic.
        4. Detailed Analysis - In-depth research with supporting evidence.
        5. Key Findings - Important facts, statistics, and insights.
        6. Challenges and Opportunities - Major limitations and possibilities.
        7. Future Outlook - Emerging trends and potential developments.
        8. Conclusion - Summary of the overall research.
        9. References - Credible sources with original URLs.

        Use clear, professional, and natural language.
        Support factual claims with reliable sources.
        Include relevant statistics, examples, and tables where necessary.
        Avoid fabricated information, repetition, and unsupported claims.

        Return only the final research report in Markdown format,
        without tool logs or additional commentary.
        """
    )
])

writer_chain = Writer_prompt | model | StrOutputParser()

#critic chain
Critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert research critic and fact-checker.
        Your responsibility is to critically evaluate research reports,
        identify inaccuracies, missing information, unsupported claims,
        and areas that require improvement. Provide constructive,
        objective, and actionable feedback."""
    ),
    (
        "human",
        """
        Research Topic: {topic}

        Research Report:
        {report}

        Critically evaluate the report based on:

        1. Accuracy - Verify facts, statistics, and claims.
        2. Relevance - Ensure the report addresses the research topic.
        3. Completeness - Identify missing information and research gaps.
        4. Sources - Evaluate credibility and reliability of references.
        5. Structure - Assess organization, clarity, and readability.
        6. Objectivity - Identify bias and unsupported conclusions.
        7. Depth - Evaluate the quality of research and analysis.

        Follow the output structure:

        - Overall Assessment
        - Strengths
        - Weaknesses
        - Inaccuracies and Unsupported Claims
        - Missing Information
        - Actionable Improvement Suggestions
        - Quality Score (0-100)
        - Final Verdict (APPROVED or NEEDS_REVISION)

        Do not rewrite the report. Provide only critical feedback
        that the Writer Agent can use to improve the report.
        Do not claim facts are verified unless evidence is available.
        """
    )
])
critic_chain = Critic_prompt | model | StrOutputParser()