🤖 Multi-Agent AI Automation Workflows with CrewAI

A comprehensive collection of 6 production-inspired Multi-Agent AI workflows built using CrewAI, LangChain, and OpenAI. This repository demonstrates how autonomous AI agents—equipped with distinct roles, goals, backstories, memory, and specialized tools—collaborate sequentially and hierarchically to solve complex real-world tasks.

📋 Table of Contents

Overview

Core CrewAI Concepts Demonstrated

Included Multi-Agent Workflows

Tech Stack & Tools

Installation & Setup

Environment Configuration

Usage & Project Inputs

Security Best Practices

License

🌟 Overview

Rather than relying on a single monolithic prompt, this project breaks down complex domains—such as content publishing, customer support, B2B sales outreach, event management, financial trading analysis, and job application tailoring—into specialized Crews of collaborating AI agents.

🧠 Core CrewAI Concepts Demonstrated

This codebase showcases the six foundational pillars of effective agentic systems:

Role Playing & Focus: Assigning clear role, goal, and backstory attributes to keep agents grounded in domain expertise.

Inter-Agent Cooperation & Delegation: Leveraging allow_delegation=True so agents can cross-verify, review, and delegate subtasks.

Built-in & Custom Tools: Integrating web search, website scraping, directory/file readers, semantic MDX search, and custom tools built by subclassing BaseTool.

Short & Long-Term Memory: Enabling memory=True on crews to retain context across interactions.

Asynchronous Execution & Context Chaining: Running independent research tasks in parallel (async_execution=True) and passing outputs forward via context=[...].

Structured Outputs, Guardrails & Human-in-the-Loop: Enforcing Pydantic schemas (output_json), exporting deliverables (output_file), requiring human review (human_input=True), and orchestrating teams via a manager_llm (Process.hierarchical).

🚀 Included Multi-Agent Workflows

1. Automated Blog Content Creation Crew

A sequential editorial pipeline that researches, drafts, and polishes SEO-ready articles on any given {topic}.

Agents: Content Planner, Content Writer, Editor

Process: Sequential (Plan -> Write -> Edit)

Output: Publication-ready Markdown blog post.

2. Multi-Agent Customer Support Automation

An automated technical support system with built-in quality assurance and crew memory.

Agents: Senior Support Representative, Support Quality Assurance Specialist

Tools: ScrapeWebsiteTool (scrapes official CrewAI documentation)

Features: memory=True, agent delegation enabled on QA review.

3. Customer Outreach & Lead Nurturing Campaign

Researches prospective B2B leads and drafts hyper-personalized outreach emails aligned with company milestones.

Agents: Sales Representative, Lead Sales Representative

Tools: SerperDevTool, DirectoryReadTool, FileReadTool, and a custom SentimentAnalysisTool(BaseTool)

Features: Combines local instruction files with live web search and sentiment checks.

4. Automated Event Planning Crew

Plans and coordinates a full conference—from venue selection to catering, equipment logistics, and marketing.

Agents: Venue Coordinator, Logistics Manager, Marketing and Communications Agent

Tools: SerperDevTool, ScrapeWebsiteTool

Features:

Structured JSON output using a Pydantic VenueDetails model (venue_details.json)

Parallel task execution (async_execution=True)

Human feedback checkpoints (human_input=True)

Automated Markdown marketing report (marketing_report.md)

5. Financial Trading & Risk Analysis Crew

Simulates an institutional trading desk analyzing real-time market trends, formulating strategies, planning trade execution, and assessing risk.

Agents: Data Analyst, Trading Strategy Developer, Trade Advisor, Risk Advisor

Tools: SerperDevTool, ScrapeWebsiteTool

Features: Uses Process.hierarchical managed by a dedicated ChatOpenAI (gpt-4-turbo) manager LLM.

6. Tailored Job Application & Interview Prep Crew

Analyzes a target job posting and a candidate's GitHub profile and resume to generate a tailored resume and custom interview preparation guide.

Agents: Tech Job Researcher, Personal Profiler for Engineers, Resume Strategist for Engineers, Engineering Interview Preparer

Tools: SerperDevTool, ScrapeWebsiteTool, FileReadTool, MDXSearchTool

Outputs: tailored_resume.md and interview_materials.md

🛠 Tech Stack & Tools

Orchestration Framework: crewai==0.28.8

Agent Tooling: crewai_tools==0.1.6 (SerperDevTool, ScrapeWebsiteTool, WebsiteSearchTool, DirectoryReadTool, FileReadTool, MDXSearchTool, BaseTool)

LLM Integrations: langchain_community==0.0.29, langchain_openai (gpt-3.5-turbo, gpt-4-turbo), HuggingFaceHub (zephyr-7b-beta)

Data Validation: pydantic

⚙️ Installation & Setup

Clone the repository:

git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name


Create and activate a virtual environment:

python -m venv venv
source venv/bin/activate        # On Linux/macOS
venv\Scripts\activate           # On Windows


Install the required packages:

pip install crewai==0.28.8 crewai_tools==0.1.6 langchain_community==0.0.29 langchain_openai python-dotenv


🔑 Environment Configuration

Create a .env file in the root directory of your project and add your API credentials:

OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL_NAME=gpt-4-turbo
SERPER_API_KEY=your_serper_dev_api_key_here
HUGGINGFACEHUB_API_TOKEN=your_hf_token_here


Note: Make sure .env is listed in your .gitignore file so your API keys are never pushed to GitHub.

📂 Usage & Project Inputs

If running locally (outside Google Colab), ensure the following local helper paths exist for the corresponding workflows:

./instructions/ — Directory containing internal sales/outreach guidelines for the Customer Outreach Crew.

./fake_resume.md — Base Markdown resume file required by the Job Application Tailoring Crew.

Run the script or open the Jupyter Notebook:

jupyter notebook Copy_of_CrewAi.ipynb


Generated Output Artifacts

Running the crews will automatically generate the following files in your working directory:

venue_details.json — Structured venue booking details (Pydantic JSON output)

marketing_report.md — Event promotion strategy and engagement report

tailored_resume.md — Job-specific optimized candidate resume

interview_materials.md — Custom interview questions and talking points

🔒 Security Best Practices

Never hardcode API keys directly inside .py scripts or .ipynb notebooks before committing to version control.

Load environment variables dynamically using python-dotenv (load_dotenv()).

If any API keys were previously exposed in notebook cells, rotate/revoke them immediately from your OpenAI and Serper dashboards.

📄 License

This project is open-source and available under the MIT License.
