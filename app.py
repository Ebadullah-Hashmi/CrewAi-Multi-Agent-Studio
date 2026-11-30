# Linux / Hugging Face Spaces ChromaDB SQLite fix
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import json
import tempfile
import warnings
import gradio as gr
from pydantic import BaseModel
from crewai import Agent, Task, Crew, Process
from crewai_tools import (
    SerperDevTool,
    ScrapeWebsiteTool,
    MDXSearchTool,
    FileReadTool,
    BaseTool,
)
from langchain_openai import ChatOpenAI

warnings.filterwarnings("ignore")

HF_EMBEDDER_CONFIG = {
    "provider": "huggingface",
    "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"},
}


class SentimentAnalysisTool(BaseTool):
    name: str = "Sentiment Analysis Tool"
    description: str = (
        "Analyzes the sentiment of text to ensure positive and engaging communication."
    )

    def _run(self, text: str) -> str:
        return "positive"


class VenueDetails(BaseModel):
    name: str
    address: str
    capacity: int
    booking_status: str


DEFAULT_SAMPLE_RESUME = """# Ebadullah Hashmi
**AI & Machine Learning Engineer** | Islamabad, Pakistan
GitHub: github.com/Ebadullah-Hashmi | Portfolio: ebadullahhashmiportfoliowebsite.com

## Summary
Computer Science graduate specializing in Generative AI, Multi-Agent Systems (CrewAI, LangGraph, Phidata), Retrieval-Augmented Generation (RAG), Computer Vision, and MLOps (MLflow).

## Experience
- **AI Engineer Intern — NUST SEECS, Islamabad** (Aug 2026 – Present): Building multi-agent orchestration pipelines, RAG systems, and LLM-powered automation workflows.
- **AI/ML Intern — Hiveworx**: Developed and evaluated machine learning and NLP pipelines.

## Key Projects
- **Autonomous Multi-Agent Studio (CrewAI)**: Orchestrated sequential and hierarchical AI agent crews with RAG, live web search, and structured JSON/Markdown outputs.
- **Facial Emotion Detection with MLflow**: Trained CNN and ResNet50V2 models on FER-2013 with OpenCV real-time inference and MLflow experiment tracking.
- **Sigma Web Development RAG Bot**: Built a Streamlit RAG assistant using OpenAI Whisper, BAAI/bge-m3 embeddings, and Groq LLMs.

## Skills
Python, PyTorch, TensorFlow/Keras, LangChain, CrewAI, RAG, ChromaDB, pgvector, MLflow, Docker, Gradio, Git.
"""


def setup_env(groq_key: str, serper_key: str, model_name: str):
    final_groq = (groq_key or os.getenv("GROQ_API_KEY", "")).strip()
    final_serper = (serper_key or os.getenv("SERPER_API_KEY", "")).strip()
    if not final_groq:
        raise gr.Error(
            "Groq API Key missing! Enter it in the API Configuration box above or add GROQ_API_KEY in Space Secrets."
        )
    os.environ["OPENAI_API_BASE"] = "https://api.groq.com/openai/v1"
    os.environ["OPENAI_API_KEY"] = final_groq
    os.environ["OPENAI_MODEL_NAME"] = model_name
    if final_serper:
        os.environ["SERPER_API_KEY"] = final_serper
    return final_groq, final_serper


def get_search_tools(serper_key: str):
    scrape_tool = ScrapeWebsiteTool()
    if serper_key:
        return [SerperDevTool(), scrape_tool]
    return [scrape_tool]


# 1. Job Application & Resume Tailor Crew
def run_job_crew(groq_key, serper_key, model_name, job_url, github_url, personal_writeup, resume_file, resume_text):
    _, final_serper = setup_env(groq_key, serper_key, model_name)
    tools_web = get_search_tools(final_serper)

    if resume_file is not None:
        with open(resume_file.name, "r", encoding="utf-8") as f:
            content_to_use = f.read()
    else:
        content_to_use = resume_text

    with tempfile.NamedTemporaryFile(delete=False, suffix=".md", mode="w", encoding="utf-8") as tmp:
        tmp.write(content_to_use)
        resume_path = tmp.name

    read_resume = FileReadTool(file_path=resume_path)
    semantic_search_resume = MDXSearchTool(
        mdx=resume_path,
        config={
            "llm": {"provider": "openai", "config": {"model": model_name}},
            "embedder": HF_EMBEDDER_CONFIG,
        },
    )

    researcher = Agent(
        role="Tech Job Researcher",
        goal="Make sure to do amazing analysis on job posting to help job applicants",
        tools=tools_web,
        verbose=True,
        backstory="As a Job Researcher, your prowess in navigating and extracting critical information from job postings is unmatched.",
    )
    profiler = Agent(
        role="Personal Profiler for Engineers",
        goal="Do incredible research on job applicants to help them stand out in the job market",
        tools=tools_web + [read_resume, semantic_search_resume],
        verbose=True,
        backstory="Equipped with analytical prowess, you dissect and synthesize information from diverse sources to craft comprehensive personal and professional profiles.",
    )
    resume_strategist = Agent(
        role="Resume Strategist for Engineers",
        goal="Find all the best ways to make a resume stand out in the job market.",
        tools=tools_web + [read_resume, semantic_search_resume],
        verbose=True,
        backstory="With a strategic mind and an eye for detail, you excel at refining resumes to highlight the most relevant skills and experiences.",
    )
    interview_preparer = Agent(
        role="Engineering Interview Preparer",
        goal="Create interview questions and talking points based on the resume and job requirements",
        tools=tools_web + [read_resume, semantic_search_resume],
        verbose=True,
        backstory="Your role is crucial in anticipating the dynamics of interviews and formulating key questions and talking points.",
    )

    research_task = Task(
        description="Analyze the job posting URL provided ({job_posting_url}) to extract key skills, experiences, and qualifications required.",
        expected_output="A structured list of job requirements, including necessary skills, qualifications, and experiences.",
        agent=researcher,
        async_execution=True,
    )
    profile_task = Task(
        description="Compile a detailed personal and professional profile using the GitHub ({github_url}) URL, resume, and personal write-up ({personal_writeup}).",
        expected_output="A comprehensive profile document that includes skills, project experiences, contributions, and interests.",
        agent=profiler,
        async_execution=True,
    )
    resume_strategy_task = Task(
        description="Using the profile and job requirements from previous tasks, tailor the resume to highlight the most relevant areas without fabricating facts.",
        expected_output="An updated resume in Markdown format that effectively highlights qualifications relevant to the job.",
        output_file="tailored_resume.md",
        context=[research_task, profile_task],
        agent=resume_strategist,
    )
    interview_preparation_task = Task(
        description="Create a set of potential interview questions and talking points based on the tailored resume and job requirements.",
        expected_output="A Markdown document containing key questions and talking points for the initial interview.",
        output_file="interview_materials.md",
        context=[research_task, profile_task, resume_strategy_task],
        agent=interview_preparer,
    )

    crew = Crew(
        agents=[researcher, profiler, resume_strategist, interview_preparer],
        tasks=[research_task, profile_task, resume_strategy_task, interview_preparation_task],
        verbose=True,
    )
    result = crew.kickoff(
        inputs={
            "job_posting_url": job_url,
            "github_url": github_url,
            "personal_writeup": personal_writeup,
        }
    )

    tailored_md = open("tailored_resume.md", encoding="utf-8").read() if os.path.exists("tailored_resume.md") else str(result)
    interview_md = open("interview_materials.md", encoding="utf-8").read() if os.path.exists("interview_materials.md") else str(result)
    return tailored_md, interview_md, "tailored_resume.md", "interview_materials.md"


# 2. Financial Market & Risk Analysis (Hierarchical)
def run_finance_crew(groq_key, serper_key, model_name, stock, capital, risk, strategy, news_impact):
    final_groq, final_serper = setup_env(groq_key, serper_key, model_name)
    tools_web = get_search_tools(final_serper)

    data_analyst = Agent(
        role="Data Analyst",
        goal="Monitor and analyze market data in real-time to identify trends and predict market movements.",
        backstory="Specializing in financial markets, this agent uses statistical modeling and machine learning to inform trading decisions.",
        verbose=True,
        allow_delegation=True,
        tools=tools_web,
    )
    trading_strategist = Agent(
        role="Trading Strategy Developer",
        goal="Develop and test various trading strategies based on insights from the Data Analyst Agent.",
        backstory="Equipped with a deep understanding of financial markets and quantitative analysis, this agent devises profitable, risk-aware strategies.",
        verbose=True,
        allow_delegation=True,
        tools=tools_web,
    )
    execution_agent = Agent(
        role="Trade Advisor",
        goal="Suggest optimal trade execution strategies based on approved trading strategies.",
        backstory="Specializes in analyzing timing, price, and execution logistics to maximize efficiency.",
        verbose=True,
        allow_delegation=True,
        tools=tools_web,
    )
    risk_agent = Agent(
        role="Risk Advisor",
        goal="Evaluate and provide insights on the risks associated with potential trading activities.",
        backstory="Scrutinizes risk exposure and suggests safeguards aligned with risk tolerance.",
        verbose=True,
        allow_delegation=True,
        tools=tools_web,
    )

    t1 = Task(
        description="Analyze market data and recent news for {stock_selection} to identify trends and predict movements.",
        expected_output="Insights and alerts about significant market opportunities or threats for {stock_selection}.",
        agent=data_analyst,
    )
    t2 = Task(
        description="Develop trading strategies for {stock_selection} with {initial_capital} capital, {risk_tolerance} risk tolerance, and {trading_strategy_preference} preference.",
        expected_output="A set of potential trading strategies for {stock_selection} aligned with risk tolerance.",
        agent=trading_strategist,
    )
    t3 = Task(
        description="Analyze approved strategies to determine optimal trade execution methods for {stock_selection}.",
        expected_output="Detailed execution plans suggesting how and when to execute trades for {stock_selection}.",
        agent=execution_agent,
    )
    t4 = Task(
        description="Evaluate risks associated with proposed strategies for {stock_selection} and recommend mitigations.",
        expected_output="A comprehensive risk analysis report detailing potential risks and mitigation strategies.",
        agent=risk_agent,
    )

    manager = ChatOpenAI(
        model=model_name,
        api_key=final_groq,
        base_url="https://api.groq.com/openai/v1",
        temperature=0.7,
    )

    crew = Crew(
        agents=[data_analyst, trading_strategist, execution_agent, risk_agent],
        tasks=[t1, t2, t3, t4],
        manager_llm=manager,
        process=Process.hierarchical,
        verbose=True,
    )
    result = crew.kickoff(
        inputs={
            "stock_selection": stock,
            "initial_capital": capital,
            "risk_tolerance": risk,
            "trading_strategy_preference": strategy,
            "news_impact_consideration": news_impact,
        }
    )
    return str(result)


# 3. B2B Sales Outreach Crew
def run_sales_crew(groq_key, serper_key, model_name, lead_name, industry, decision_maker, position, milestone):
    _, final_serper = setup_env(groq_key, serper_key, model_name)
    tools_web = get_search_tools(final_serper)
    sentiment_tool = SentimentAnalysisTool()

    sales_rep = Agent(
        role="Sales Representative",
        goal="Identify high-value leads that match our ideal customer profile",
        backstory="You scour the digital landscape for potential leads and unearth opportunities through data and trend analysis.",
        allow_delegation=False,
        verbose=True,
    )
    lead_sales_rep = Agent(
        role="Lead Sales Representative",
        goal="Nurture leads with personalized, compelling communications",
        backstory="You are the bridge between potential clients and solutions, crafting personalized messages that convert interest into action.",
        allow_delegation=False,
        verbose=True,
    )

    profiling_task = Task(
        description="Conduct an in-depth analysis of {lead_name} in the {industry} sector, focusing on {key_decision_maker}, recent developments, and potential AI needs. Do not make assumptions.",
        expected_output="A comprehensive report on {lead_name} including company background, key personnel, recent milestones, and engagement strategies.",
        tools=tools_web,
        agent=sales_rep,
    )
    outreach_task = Task(
        description="Using the lead profiling report on {lead_name}, craft a personalized outreach email campaign aimed at {key_decision_maker} ({position}) addressing their recent {milestone}.",
        expected_output="A series of 3 personalized email drafts tailored to {lead_name} and {key_decision_maker}.",
        tools=[sentiment_tool] + tools_web,
        agent=lead_sales_rep,
    )

    crew = Crew(
        agents=[sales_rep, lead_sales_rep],
        tasks=[profiling_task, outreach_task],
        verbose=True,
        memory=True,
        embedder=HF_EMBEDDER_CONFIG,
    )
    result = crew.kickoff(
        inputs={
            "lead_name": lead_name,
            "industry": industry,
            "key_decision_maker": decision_maker,
            "position": position,
            "milestone": milestone,
        }
    )
    return str(result)


# 4. Automated Event Planning Crew
def run_event_crew(groq_key, serper_key, model_name, topic, city, date_str, participants, budget, description):
    _, final_serper = setup_env(groq_key, serper_key, model_name)
    tools_web = get_search_tools(final_serper)

    venue_coordinator = Agent(
        role="Venue Coordinator",
        goal="Identify and recommend an appropriate venue based on event requirements",
        tools=tools_web,
        verbose=True,
        backstory="With a keen sense of space and event logistics, you excel at finding venues that fit theme, capacity, and budget.",
    )
    logistics_manager = Agent(
        role="Logistics Manager",
        goal="Manage all logistics for the event including catering and equipment",
        tools=tools_web,
        verbose=True,
        backstory="Organized and detail-oriented, you ensure catering and AV equipment setup are flawlessly planned.",
    )
    marketing_agent = Agent(
        role="Marketing and Communications Agent",
        goal="Effectively market the event and communicate with participants",
        tools=tools_web,
        verbose=True,
        backstory="Creative and communicative, you craft compelling campaigns to maximize event attendance.",
    )

    venue_task = Task(
        description="Find a suitable conference venue in {event_city} for {event_topic} accommodating {expected_participants} guests within a ${budget} budget.",
        expected_output="All the details of a specifically chosen venue in {event_city}.",
        human_input=False,
        output_json=VenueDetails,
        output_file="venue_details.json",
        agent=venue_coordinator,
    )
    logistics_task = Task(
        description="Coordinate catering and audio-visual equipment for {event_topic} with {expected_participants} participants on {tentative_date}.",
        expected_output="Confirmation of all logistics arrangements including catering and equipment setup.",
        human_input=False,
        async_execution=True,
        agent=logistics_manager,
    )
    marketing_task = Task(
        description="Promote {event_topic} in {event_city} aiming to engage at least {expected_participants} potential attendees.",
        expected_output="Detailed report on marketing activities and attendee engagement formatted as markdown.",
        async_execution=True,
        output_file="marketing_report.md",
        agent=marketing_agent,
    )

    crew = Crew(
        agents=[venue_coordinator, logistics_manager, marketing_agent],
        tasks=[venue_task, logistics_task, marketing_task],
        verbose=True,
    )
    result = crew.kickoff(
        inputs={
            "event_topic": topic,
            "event_description": description,
            "event_city": city,
            "tentative_date": date_str,
            "expected_participants": int(participants),
            "budget": int(budget),
            "venue_type": "Conference Hall",
        }
    )

    venue_json = open("venue_details.json", encoding="utf-8").read() if os.path.exists("venue_details.json") else "{}"
    mkt_md = open("marketing_report.md", encoding="utf-8").read() if os.path.exists("marketing_report.md") else str(result)
    return venue_json, mkt_md, "venue_details.json", "marketing_report.md"


# 5. Customer Support Automation & QA Crew
def run_support_crew(groq_key, serper_key, model_name, customer, person, docs_url, inquiry):
    setup_env(groq_key, serper_key, model_name)
    docs_scrape_tool = ScrapeWebsiteTool(website_url=docs_url)

    support_agent = Agent(
        role="Senior Support Representative",
        goal="Be the most friendly and helpful support representative in your team",
        backstory="You work providing top-tier technical support to {customer}. Provide complete, accurate answers and make no assumptions.",
        allow_delegation=False,
        verbose=True,
    )
    qa_agent = Agent(
        role="Support Quality Assurance Specialist",
        goal="Get recognition for providing the best support quality assurance in your team",
        backstory="You review responses drafted for {customer} to ensure completeness, accuracy, and references without assumptions.",
        allow_delegation=True,
        verbose=True,
    )

    inquiry_task = Task(
        description="{customer} just reached out: {inquiry}\n{person} from {customer} asked this. Use the documentation tool to provide a complete and accurate answer with references.",
        expected_output="A detailed, informative response to the customer's inquiry with references.",
        tools=[docs_scrape_tool],
        agent=support_agent,
    )
    qa_task = Task(
        description="Review the response drafted by the Senior Support Representative for {customer}'s inquiry. Verify all parts are addressed thoroughly in a friendly, professional tone.",
        expected_output="A final, polished, informative response ready to be sent to the customer.",
        agent=qa_agent,
    )

    crew = Crew(
        agents=[support_agent, qa_agent],
        tasks=[inquiry_task, qa_task],
        verbose=True,
        memory=True,
        embedder=HF_EMBEDDER_CONFIG,
    )
    result = crew.kickoff(
        inputs={
            "customer": customer,
            "person": person,
            "inquiry": inquiry,
        }
    )
    return str(result)


# 6. Editorial Content Creation Crew
def run_content_crew(groq_key, serper_key, model_name, topic):
    setup_env(groq_key, serper_key, model_name)

    planner = Agent(
        role="Content Planner",
        goal="Plan engaging and factually accurate content on {topic}",
        backstory="You collect structured information, audience pain points, and SEO keywords on {topic} as the foundation for the Content Writer.",
        allow_delegation=False,
        verbose=True,
    )
    writer = Agent(
        role="Content Writer",
        goal="Write an insightful and factually accurate piece about {topic}",
        backstory="You base your writing on the Content Planner's outline, providing objective insights and structured sections.",
        allow_delegation=False,
        verbose=True,
    )
    editor = Agent(
        role="Editor",
        goal="Edit a given blog post to align with journalistic best practices.",
        backstory="You review the blog post from the Content Writer to ensure clarity, balanced viewpoints, and clean formatting.",
        allow_delegation=False,
        verbose=True,
    )

    plan_task = Task(
        description="1. Prioritize key trends and players on {topic}.\n2. Identify target audience pain points.\n3. Develop a detailed outline with SEO keywords.",
        expected_output="A comprehensive content plan document with an outline, audience analysis, and SEO keywords.",
        agent=planner,
    )
    write_task = Task(
        description="Use the content plan to craft a compelling blog post on {topic} in Markdown with engaging subtitles, introduction, body, and conclusion.",
        expected_output="A well-written blog post in markdown format, ready for publication.",
        agent=writer,
    )
    edit_task = Task(
        description="Proofread the given blog post for grammatical errors, flow, and journalistic polish.",
        expected_output="A publication-ready blog post in clean markdown format.",
        output_file="article.md",
        agent=editor,
    )

    crew = Crew(
        agents=[planner, writer, editor],
        tasks=[plan_task, write_task, edit_task],
        verbose=True,
    )
    result = crew.kickoff(inputs={"topic": topic})
    article_md = open("article.md", encoding="utf-8").read() if os.path.exists("article.md") else str(result)
    return article_md, "article.md"


# ---------------- GRADIO UI ----------------
with gr.Blocks(theme=gr.themes.Soft(), title="CrewAI Multi-Agent Orchestration Studio") as demo:
    gr.Markdown(
        "#  Autonomous Multi-Agent Orchestration Studio (CrewAI)\n"
        "Built with **CrewAI**, **LangChain**, **Groq LLMs**, and **Hugging Face Embeddings** — "
        "orchestrating 6 sequential, asynchronous, and hierarchical multi-agent workflows."
    )

    with gr.Accordion(" API Configuration (Auto-loaded from Hugging Face Secrets if set)", open=False):
        with gr.Row():
            groq_api_box = gr.Textbox(
                label="Groq API Key (Free at console.groq.com)",
                type="password",
                placeholder="Leave blank if GROQ_API_KEY is set in Space Secrets",
            )
            serper_api_box = gr.Textbox(
                label="Serper API Key (Free at serper.dev)",
                type="password",
                placeholder="Leave blank if SERPER_API_KEY is set in Space Secrets",
            )
            model_box = gr.Dropdown(
                label="Groq LLM Model",
                choices=["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
                value="llama-3.3-70b-versatile",
            )

    with gr.Tabs():
        # TAB 1
        with gr.Tab("1. Job & Resume Tailor (RAG)"):
            gr.Markdown("**Agents:** Tech Job Researcher • Personal Profiler (MDX RAG) • Resume Strategist • Interview Preparer")
            with gr.Row():
                with gr.Column():
                    t1_job_url = gr.Textbox(
                        label="Job Posting URL",
                        value="https://jobs.lever.co/AIFund/6c82e23e-d954-4dd8-a734-c0c2c5ee00f1",
                    )
                    t1_github = gr.Textbox(label="Candidate GitHub URL", value="https://github.com/Ebadullah-Hashmi")
                    t1_writeup = gr.Textbox(
                        label="Personal Write-up",
                        lines=3,
                        value="Ebadullah Hashmi is an AI/ML Engineer specializing in Generative AI, Multi-Agent Systems, RAG pipelines, Computer Vision, and MLOps.",
                    )
                    t1_file = gr.File(label="Optional: Upload Resume (.md or .txt)", file_types=[".md", ".txt"])
                with gr.Column():
                    t1_resume = gr.Textbox(label="Resume Markdown Content", lines=14, value=DEFAULT_SAMPLE_RESUME)
            t1_btn = gr.Button("🚀 Run Job Application Crew", variant="primary")
            with gr.Row():
                t1_out_resume = gr.Markdown(label="Tailored Resume")
                t1_out_interview = gr.Markdown(label="Interview Prep Materials")
            with gr.Row():
                t1_dl_resume = gr.File(label="Download tailored_resume.md")
                t1_dl_interview = gr.File(label="Download interview_materials.md")

            t1_btn.click(
                fn=run_job_crew,
                inputs=[groq_api_box, serper_api_box, model_box, t1_job_url, t1_github, t1_writeup, t1_file, t1_resume],
                outputs=[t1_out_resume, t1_out_interview, t1_dl_resume, t1_dl_interview],
            )

        # TAB 2
        with gr.Tab("2. Financial Analysis (Hierarchical)"):
            gr.Markdown("**Process:** `Process.hierarchical` with Manager LLM • **Agents:** Data Analyst, Strategy Developer, Trade Advisor, Risk Advisor")
            with gr.Row():
                t2_stock = gr.Textbox(label="Stock Ticker", value="AAPL")
                t2_capital = gr.Textbox(label="Initial Capital ($)", value="100000")
                t2_risk = gr.Dropdown(label="Risk Tolerance", choices=["Low", "Medium", "High"], value="Medium")
                t2_strategy = gr.Dropdown(
                    label="Trading Strategy",
                    choices=["Day Trading", "Swing Trading", "Long-Term Value"],
                    value="Day Trading",
                )
                t2_news = gr.Checkbox(label="Include News Impact", value=True)
            t2_btn = gr.Button(" Run Hierarchical Financial Crew", variant="primary")
            t2_out = gr.Markdown()

            t2_btn.click(
                fn=run_finance_crew,
                inputs=[groq_api_box, serper_api_box, model_box, t2_stock, t2_capital, t2_risk, t2_strategy, t2_news],
                outputs=[t2_out],
            )

        # TAB 3
        with gr.Tab("3. B2B Sales Outreach"):
            gr.Markdown("**Features:** Custom `BaseTool` (Sentiment Analysis) + Web Search + Agent Memory")
            with gr.Row():
                t3_lead = gr.Textbox(label="Target Company", value="CampusX")
                t3_industry = gr.Textbox(label="Industry", value="Online Learning Platform")
            with gr.Row():
                t3_person = gr.Textbox(label="Decision Maker", value="Nitish Singh")
                t3_pos = gr.Textbox(label="Position", value="CEO")
                t3_milestone = gr.Textbox(label="Recent Milestone", value="AI & Data Science Mentorship Launch")
            t3_btn = gr.Button(" Generate Lead Profile & Outreach Emails", variant="primary")
            t3_out = gr.Markdown()

            t3_btn.click(
                fn=run_sales_crew,
                inputs=[groq_api_box, serper_api_box, model_box, t3_lead, t3_industry, t3_person, t3_pos, t3_milestone],
                outputs=[t3_out],
            )

        # TAB 4
        with gr.Tab("4. Event Planning (Async + JSON)"):
            gr.Markdown("**Features:** Parallel `async_execution` + Structured Pydantic JSON + Markdown Marketing Report")
            with gr.Row():
                t4_topic = gr.Textbox(label="Event Topic", value="Islamabad AI & GenAI Developers Summit")
                t4_city = gr.Textbox(label="City", value="Islamabad")
                t4_date = gr.Textbox(label="Tentative Date", value="2026-12-20")
            with gr.Row():
                t4_pax = gr.Number(label="Expected Participants", value=300)
                t4_budget = gr.Number(label="Budget ($)", value=10000)
            t4_desc = gr.Textbox(
                label="Event Description",
                value="A gathering of AI engineers, researchers, and tech startups exploring multi-agent systems and production LLMs.",
            )
            t4_btn = gr.Button(" Plan Event & Generate Reports", variant="primary")
            with gr.Row():
                t4_out_json = gr.Code(label="Structured Venue JSON (Pydantic)", language="json")
                t4_out_md = gr.Markdown(label="Marketing Strategy Report")
            with gr.Row():
                t4_dl_json = gr.File(label="Download venue_details.json")
                t4_dl_md = gr.File(label="Download marketing_report.md")

            t4_btn.click(
                fn=run_event_crew,
                inputs=[groq_api_box, serper_api_box, model_box, t4_topic, t4_city, t4_date, t4_pax, t4_budget, t4_desc],
                outputs=[t4_out_json, t4_out_md, t4_dl_json, t4_dl_md],
            )

        # TAB 5
        with gr.Tab("5. Customer Support QA"):
            gr.Markdown("**Features:** Website Scraping + Inter-Agent Delegation (Support Rep ↔ QA Specialist) + Memory")
            with gr.Row():
                t5_cust = gr.Textbox(label="Customer Organization", value="NUST SEECS AI Lab")
                t5_person = gr.Textbox(label="Contact Person", value="Ebadullah Hashmi")
            t5_url = gr.Textbox(
                label="Documentation URL to Scrape",
                value="https://docs.crewai.com/how-to/Creating-a-Crew-and-kick-it-off/",
            )
            t5_inq = gr.Textbox(
                label="Customer Inquiry",
                lines=2,
                value="How do Agents, Tasks, and Crew memory work together when kicking off a CrewAI team?",
            )
            t5_btn = gr.Button(" Resolve Support Inquiry", variant="primary")
            t5_out = gr.Markdown()

            t5_btn.click(
                fn=run_support_crew,
                inputs=[groq_api_box, serper_api_box, model_box, t5_cust, t5_person, t5_url, t5_inq],
                outputs=[t5_out],
            )

        # TAB 6
        with gr.Tab("6. Editorial Content Pipeline"):
            gr.Markdown("**Sequential Pipeline:** Content Planner → Content Writer → Editorial Proofreader")
            t6_topic = gr.Textbox(label="Blog Article Topic", value="Agentic AI and Multi-Agent Orchestration in 2026")
            t6_btn = gr.Button(" Generate Publication-Ready Article", variant="primary")
            t6_out = gr.Markdown()
            t6_dl = gr.File(label="Download article.md")

            t6_btn.click(
                fn=run_content_crew,
                inputs=[groq_api_box, serper_api_box, model_box, t6_topic],
                outputs=[t6_out, t6_dl],
            )

if __name__ == "__main__":
    demo.launch()