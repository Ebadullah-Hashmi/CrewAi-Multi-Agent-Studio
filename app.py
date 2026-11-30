# Linux / Hugging Face Spaces ChromaDB SQLite fix (safely ignored on Windows)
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
import streamlit as st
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

st.set_page_config(
    page_title="CrewAI Multi-Agent Orchestration Studio",
    page_icon=" ",
    layout="wide",
)

# Local free embedder config so Crew Memory & MDX RAG work without OpenAI API billing
HF_EMBEDDER_CONFIG = {
    "provider": "huggingface",
    "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"},
}


# Custom Tool from Notebook (Crew 3)
class SentimentAnalysisTool(BaseTool):
    name: str = "Sentiment Analysis Tool"
    description: str = (
        "Analyzes the sentiment of text to ensure positive and engaging communication."
    )

    def _run(self, text: str) -> str:
        return "positive"


# Pydantic Schema from Notebook (Crew 4)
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
Python, PyTorch, TensorFlow/Keras, LangChain, CrewAI, RAG, ChromaDB, pgvector, MLflow, Docker, Streamlit, Git.
"""


def configure_llm_env(groq_key: str, serper_key: str, model_name: str):
    os.environ["OPENAI_API_BASE"] = "https://api.groq.com/openai/v1"
    os.environ["OPENAI_API_KEY"] = groq_key
    os.environ["OPENAI_MODEL_NAME"] = model_name
    if serper_key:
        os.environ["SERPER_API_KEY"] = serper_key


def get_search_tools(serper_key: str):
    scrape_tool = ScrapeWebsiteTool()
    if serper_key:
        return [SerperDevTool(), scrape_tool]
    return [scrape_tool]


# ---------------- SIDEBAR ----------------
st.sidebar.title("CrewAI Agent Studio")
st.sidebar.caption("6 Autonomous Multi-Agent Workflows")

workflow = st.sidebar.selectbox(
    "Select Multi-Agent Crew:",
    [
        "1. Job Application & Resume Tailor (RAG)",
        "2. Financial Market & Risk Analysis (Hierarchical)",
        "3. B2B Sales Outreach & Lead Profiler",
        "4. Automated Event Planning (Async + JSON)",
        "5. Customer Support & QA (with Memory)",
        "6. Editorial Content Creation Pipeline",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader(" API Configuration")
groq_api_key = st.sidebar.text_input(
    "Groq API Key (Free)",
    value=os.getenv("GROQ_API_KEY", ""),
    type="password",
    help="Get free key at console.groq.com",
)
serper_api_key = st.sidebar.text_input(
    "Serper API Key (Free Web Search)",
    value=os.getenv("SERPER_API_KEY", ""),
    type="password",
    help="Get 2,500 free searches at serper.dev",
)
selected_model = st.sidebar.selectbox(
    "Groq LLM Model",
    ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    index=0,
)

# ---------------- MAIN HEADER ----------------
st.title("Autonomous Multi-Agent Orchestration Studio")
st.markdown(
    "Built with **CrewAI**, **LangChain**, **Groq LLMs**, and **Hugging Face Embeddings** — "
    "demonstrating sequential, asynchronous, and hierarchical multi-agent collaboration."
)

if not groq_api_key:
    st.warning("Please enter your **Groq API Key** in the sidebar (or configure `GROQ_API_KEY` in Hugging Face Secrets) to run the agents.")

# ==============================================================================
# WORKFLOW 1: JOB APPLICATION & RESUME TAILOR (RAG)
# ==============================================================================
if workflow.startswith("1."):
    st.header("1. Job Application & Resume Tailoring Crew (RAG)")
    st.caption("Agents: Tech Job Researcher • Personal Profiler • Resume Strategist • Engineering Interview Preparer")

    col1, col2 = st.columns(2)
    with col1:
        job_url = st.text_input(
            "Job Posting URL",
            value="https://jobs.lever.co/AIFund/6c82e23e-d954-4dd8-a734-c0c2c5ee00f1",
        )
        github_url = st.text_input(
            "Candidate GitHub URL",
            value="https://github.com/Ebadullah-Hashmi",
        )
        uploaded_resume = st.file_uploader("Upload Resume (.md or .txt)", type=["md", "txt"])
    with col2:
        personal_writeup = st.text_area(
            "Personal Summary / Write-up",
            value="Ebadullah Hashmi is an AI/ML Engineer specializing in Generative AI, Multi-Agent Systems, RAG pipelines, Computer Vision, and MLOps with hands-on internship experience at NUST SEECS and Hiveworx.",
            height=130,
        )
        resume_text_preview = (
            uploaded_resume.read().decode("utf-8")
            if uploaded_resume
            else DEFAULT_SAMPLE_RESUME
        )
        resume_text = st.text_area("Resume Markdown Content (Editable)", value=resume_text_preview, height=160)

    if st.button("🚀 Run Job Application Crew", disabled=not groq_api_key):
        configure_llm_env(groq_api_key, serper_api_key, selected_model)
        tools_web = get_search_tools(serper_api_key)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".md", mode="w", encoding="utf-8") as tmp:
            tmp.write(resume_text)
            resume_path = tmp.name

        with st.spinner("4 Autonomous Agents are analyzing the job, profiling your resume via RAG, and preparing interview materials..."):
            read_resume = FileReadTool(file_path=resume_path)
            semantic_search_resume = MDXSearchTool(
                mdx=resume_path,
                config={
                    "llm": {"provider": "openai", "config": {"model": selected_model}},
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
                description="Using the profile and job requirements from previous tasks, tailor the resume to highlight the most relevant areas without making up any facts.",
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

        st.success("Job Application Crew Completed!")
        tab1, tab2 = st.tabs([" Tailored Resume", " Interview Prep Materials"])
        with tab1:
            if os.path.exists("tailored_resume.md"):
                tailored_content = open("tailored_resume.md", encoding="utf-8").read()
                st.markdown(tailored_content)
                st.download_button("Download tailored_resume.md", tailored_content, "tailored_resume.md")
        with tab2:
            interview_content = (
                open("interview_materials.md", encoding="utf-8").read()
                if os.path.exists("interview_materials.md")
                else str(result)
            )
            st.markdown(interview_content)
            st.download_button("Download interview_materials.md", interview_content, "interview_materials.md")

# ==============================================================================
# WORKFLOW 2: FINANCIAL MARKET & RISK ANALYSIS (HIERARCHICAL)
# ==============================================================================
elif workflow.startswith("2."):
    st.header("2. Multi-Agent Financial Market & Risk Analysis (Hierarchical)")
    st.caption("Process: Process.hierarchical with Manager LLM • Agents: Data Analyst, Trading Strategy Developer, Trade Advisor, Risk Advisor")

    c1, c2, c3 = st.columns(3)
    stock_selection = c1.text_input("Stock Ticker", value="AAPL")
    initial_capital = c2.text_input("Initial Capital ($)", value="100000")
    risk_tolerance = c3.selectbox("Risk Tolerance", ["Low", "Medium", "High"], index=1)

    c4, c5 = st.columns(2)
    trading_strategy_preference = c4.selectbox("Trading Strategy", ["Day Trading", "Swing Trading", "Long-Term Value"], index=0)
    news_impact = c5.checkbox("Include News Impact Analysis", value=True)

    if st.button(" Run Hierarchical Financial Crew", disabled=not groq_api_key):
        configure_llm_env(groq_api_key, serper_api_key, selected_model)
        tools_web = get_search_tools(serper_api_key)

        with st.spinner("Manager LLM is delegating tasks across Data Analyst, Strategy Developer, Trade Advisor, and Risk Advisor..."):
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
                description="Develop and refine trading strategies for {stock_selection} with {initial_capital} capital, {risk_tolerance} risk tolerance, and {trading_strategy_preference} preference.",
                expected_output="A set of potential trading strategies for {stock_selection} aligned with risk tolerance.",
                agent=trading_strategist,
            )
            t3 = Task(
                description="Analyze approved strategies to determine the best trade execution methods for {stock_selection}.",
                expected_output="Detailed execution plans suggesting how and when to execute trades for {stock_selection}.",
                agent=execution_agent,
            )
            t4 = Task(
                description="Evaluate risks associated with proposed strategies for {stock_selection} and recommend mitigations.",
                expected_output="A comprehensive risk analysis report detailing potential risks and mitigation strategies.",
                agent=risk_agent,
            )

            manager = ChatOpenAI(
                model=selected_model,
                api_key=groq_api_key,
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
                    "stock_selection": stock_selection,
                    "initial_capital": initial_capital,
                    "risk_tolerance": risk_tolerance,
                    "trading_strategy_preference": trading_strategy_preference,
                    "news_impact_consideration": news_impact,
                }
            )

        st.success("Financial Analysis Complete!")
        st.markdown(str(result))

# ==============================================================================
# WORKFLOW 3: B2B SALES OUTREACH & LEAD PROFILER
# ==============================================================================
elif workflow.startswith("3."):
    st.header("3. B2B Sales Outreach & Lead Profiling Crew")
    st.caption("Features: Custom BaseTool (SentimentAnalysisTool) + Web Intelligence + Crew Memory")

    c1, c2 = st.columns(2)
    lead_name = c1.text_input("Target Company Name", value="CampusX")
    industry = c2.text_input("Industry", value="Online Learning Platform")
    c3, c4, c5 = st.columns(3)
    decision_maker = c3.text_input("Key Decision Maker", value="Nitish Singh")
    position = c4.text_input("Position", value="CEO")
    milestone = c5.text_input("Recent Milestone", value="AI & Data Science Mentorship Launch")

    if st.button(" Generate Lead Profile & Outreach Emails", disabled=not groq_api_key):
        configure_llm_env(groq_api_key, serper_api_key, selected_model)
        tools_web = get_search_tools(serper_api_key)
        sentiment_tool = SentimentAnalysisTool()

        with st.spinner("Researching lead and drafting personalized outreach campaign..."):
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
                expected_output="A comprehensive report on {lead_name} including company background, key personnel, recent milestones, and personalized engagement strategies.",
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

        st.success("Outreach Campaign Generated!")
        st.markdown(str(result))

# ==============================================================================
# WORKFLOW 4: AUTOMATED EVENT PLANNING (ASYNC + PYDANTIC JSON)
# ==============================================================================
elif workflow.startswith("4."):
    st.header("4. Automated Event Planning Crew (Async + Pydantic JSON)")
    st.caption("Features: Parallel Async Tasks + Structured Pydantic JSON Output + Markdown Marketing Report")

    c1, c2 = st.columns(2)
    event_topic = c1.text_input("Event Topic", value="Islamabad AI & GenAI Developers Summit")
    event_city = c2.text_input("City", value="Islamabad")
    c3, c4, c5 = st.columns(3)
    tentative_date = c3.text_input("Tentative Date", value="2026-12-20")
    expected_participants = c4.number_input("Expected Participants", min_value=20, max_value=5000, value=300)
    budget = c5.number_input("Budget ($)", min_value=500, max_value=500000, value=10000)
    event_description = st.text_area(
        "Event Description",
        value="A gathering of AI engineers, researchers, and tech startups exploring multi-agent systems and production LLMs.",
    )

    if st.button(" Plan Event & Generate Reports", disabled=not groq_api_key):
        configure_llm_env(groq_api_key, serper_api_key, selected_model)
        tools_web = get_search_tools(serper_api_key)

        with st.spinner("Coordinating Venue, Logistics, and Marketing agents in parallel..."):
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
                    "event_topic": event_topic,
                    "event_description": event_description,
                    "event_city": event_city,
                    "tentative_date": tentative_date,
                    "expected_participants": int(expected_participants),
                    "budget": int(budget),
                    "venue_type": "Conference Hall",
                }
            )

        st.success("Event Plan Generated!")
        col_json, col_md = st.columns(2)
        with col_json:
            st.subheader(" Structured Venue JSON (Pydantic)")
            if os.path.exists("venue_details.json"):
                venue_raw = open("venue_details.json", encoding="utf-8").read()
                try:
                    st.json(json.loads(venue_raw))
                except Exception:
                    st.code(venue_raw)
                st.download_button("Download venue_details.json", venue_raw, "venue_details.json")
        with col_md:
            st.subheader(" Marketing Strategy Report")
            mkt_content = (
                open("marketing_report.md", encoding="utf-8").read()
                if os.path.exists("marketing_report.md")
                else str(result)
            )
            st.markdown(mkt_content)
            st.download_button("Download marketing_report.md", mkt_content, "marketing_report.md")

# ==============================================================================
# WORKFLOW 5: CUSTOMER SUPPORT AUTOMATION WITH QA & MEMORY
# ==============================================================================
elif workflow.startswith("5."):
    st.header("5. Multi-Agent Customer Support Automation & QA")
    st.caption("Features: Website Scraping + Inter-Agent Delegation (Support Rep ↔ QA Specialist) + Memory")

    c1, c2 = st.columns(2)
    customer = c1.text_input("Customer Organization", value="NUST SEECS AI Lab")
    person = c2.text_input("Contact Person", value="Ebadullah Hashmi")
    docs_url = st.text_input(
        "Reference Documentation URL to Scrape",
        value="https://docs.crewai.com/how-to/Creating-a-Crew-and-kick-it-off/",
    )
    inquiry = st.text_area(
        "Customer Technical Inquiry",
        value="I need help setting up a CrewAI team and kicking it off—specifically, how do Agents, Tasks, and Crew memory work together?",
    )

    if st.button(" Resolve Support Inquiry", disabled=not groq_api_key):
        configure_llm_env(groq_api_key, serper_api_key, selected_model)
        docs_scrape_tool = ScrapeWebsiteTool(website_url=docs_url)

        with st.spinner("Support Rep drafting answer and QA Specialist reviewing accuracy..."):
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

        st.success("QA-Verified Support Response Ready!")
        st.markdown(str(result))

# ==============================================================================
# WORKFLOW 6: EDITORIAL CONTENT CREATION PIPELINE
# ==============================================================================
elif workflow.startswith("6."):
    st.header("6. Multi-Agent Editorial Content Creation Pipeline")
    st.caption("Sequential Pipeline: Content Planner → Content Writer → Editorial Proofreader")

    topic = st.text_input("Blog Article Topic", value="Agentic AI and Multi-Agent Orchestration in 2026")

    if st.button(" Generate Publication-Ready Article", disabled=not groq_api_key):
        configure_llm_env(groq_api_key, serper_api_key, selected_model)

        with st.spinner("Planner, Writer, and Editor agents collaborating on your article..."):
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
                agent=editor,
            )

            crew = Crew(
                agents=[planner, writer, editor],
                tasks=[plan_task, write_task, edit_task],
                verbose=True,
            )
            result = crew.kickoff(inputs={"topic": topic})

        st.success("Article Published!")
        article_text = str(result)
        st.markdown(article_text)
        st.download_button("Download article.md", article_text, "article.md")