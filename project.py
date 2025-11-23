"""
CrewAI YouTube Channel Blog Generator - GROQ VERSION
======================================
Using GROQ API instead of OpenAI (Faster + Free Tier!)

STEP-BY-STEP IMPLEMENTATION:
1. ✅ Streamlit app with sidebar for user inputs
2. ✅ YouTube channel /videos URL as information source
3. ✅ Custom tool that searches inside one fixed YouTube channel
4. ✅ Query expansion for matching broader concepts
5. ✅ Fallback scanning using yt_dlp for new videos
6. ✅ Transcript snippets using YouTube Transcript API
7. ✅ Two CrewAI agents (Researcher + Writer)
8. ✅ Two tasks (Research + Blog Writing)
9. ✅ Sequential task execution via Crew
10. ✅ Save outputs to research-brief.md and blog-post.md
11. ✅ Display results in Streamlit tabs
12. ✅ Download functionality for final files
13. ✅ Run with: streamlit run app.py

USING: Groq API (llama-3.3-70b-versatile)
"""

import os
import re
from typing import Dict, List, Any
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from datetime import datetime


# =============================================
# STREAMLIT CONFIGURATION
# =============================================
st.set_page_config(
    page_title="CrewAI YouTube Blog Generator (Groq)",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

# GROQ API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DEFAULT_MODEL = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")

if not GROQ_API_KEY:
    st.error(
        "⚠️ **GROQ_API_KEY not found!**\n\n"
        "**Get your FREE Groq API key:**\n"
        "1. Go to: https://console.groq.com\n"
        "2. Sign up (free)\n"
        "3. Create API key\n"
        "4. Add to .env file: `GROQ_API_KEY=gsk_xxxxx`"
    )
    st.info(
        "💡 **Why Groq?**\n"
        "- ✅ FREE tier available\n"
        "- ✅ Very fast inference\n"
        "- ✅ Great models (Llama 3.3 70B)\n"
        "- ✅ No credit card required for testing"
    )
    st.stop()

# Show success message
st.success(f"✅ Groq API Key loaded! Using model: {DEFAULT_MODEL}")

# =============================================
# CONFIGURATION
# =============================================
PRESET_CHANNELS = {
    "Codanics": "https://www.youtube.com/@codanics/videos",
    "CodeBasics": "https://www.youtube.com/@codebasics/videos",
    "Krish Naik": "https://www.youtube.com/@krishnaik06/videos",
    "StatQuest": "https://www.youtube.com/@statquest/videos",
    "3Blue1Brown": "https://www.youtube.com/@3blue1brown/videos",
    "Custom URL": ""
}

# Groq Models Available
GROQ_MODELS = {
    "Llama 3.3 70B (Best Quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 70B": "llama-3.1-70b-versatile",
    "Llama 3.1 8B (Fastest)": "llama-3.1-8b-instant",
    "Mixtral 8x7B": "mixtral-8x7b-32768",
    "Gemma 2 9B": "gemma2-9b-it",
}

TOKEN_PRESETS: Dict[str, Dict[str, float]] = {
    "Ultra-Saver": {"max_tokens": 512, "temperature": 0.3},
    "Saver": {"max_tokens": 1024, "temperature": 0.4},
    "Balanced": {"max_tokens": 2048, "temperature": 0.5},
    "Detailed": {"max_tokens": 4096, "temperature": 0.6},
    "Max Output": {"max_tokens": 8000, "temperature": 0.7},
}

BLOG_STYLES = {
    "Professional": "formal, technical, academic tone",
    "Casual": "friendly, conversational with analogies",
    "Tutorial": "step-by-step instructional style",
    "Beginner-Friendly": "simple explanations, no jargon",
    "Technical Deep-Dive": "detailed technical analysis"
}


def make_llm(model_name: str, preset_key: str) -> LLM:
    """Create LLM instance for Groq"""
    p = TOKEN_PRESETS[preset_key]
    return LLM(
        model=f"groq/{model_name}",
        api_key=GROQ_API_KEY,
        temperature=p["temperature"],
        max_tokens=int(p["max_tokens"]),
    )


# =============================================
# URL VALIDATION
# =============================================
VIDEOS_URL_RE = re.compile(r"^https?://(www\.)?youtube\.com/[^?#]+/videos/?$", re.I)


def require_videos_url(s: str) -> str:
    """Validate that URL ends with /videos"""
    s = (s or "").strip()
    if not VIDEOS_URL_RE.match(s):
        raise ValueError(
            "Please paste the FULL channel videos URL ending with /videos\n"
            "Example: https://www.youtube.com/@codanics/videos"
        )
    return s


def strip_videos_tab(videos_url: str) -> str:
    """Remove /videos from URL"""
    return re.sub(r"/videos/?$", "", videos_url, flags=re.I)


# =============================================
# STEP 4: QUERY EXPANSION
# =============================================
def expand_query(q: str) -> List[str]:
    """Expand short terms into broader concepts"""
    q_norm = (q or "").strip()
    variants = [q_norm]
    lower = q_norm.lower()
    
    expansions = {
        "rag": ["retrieval augmented generation", "RAG pipeline", "RAG tutorial"],
        "llm": ["large language model", "LLM tutorial"],
        "ml": ["machine learning", "ML tutorial"],
        "dl": ["deep learning", "DL tutorial"],
        "nlp": ["natural language processing", "NLP tutorial"],
        "cv": ["computer vision", "CV tutorial"],
        "ai": ["artificial intelligence", "AI tutorial"],
        "gpt": ["GPT model", "generative pre-trained transformer"],
        "bert": ["BERT model"],
        "transformer": ["transformer architecture", "attention mechanism"],
    }
    
    if lower in expansions:
        variants.extend(expansions[lower])
    
    if " " in lower:
        variants.append(lower.replace(" ", "-"))
    if "-" in lower:
        variants.append(lower.replace("-", " "))
    
    seen = set()
    unique = []
    for v in variants:
        if v and v.lower() not in seen:
            unique.append(v)
            seen.add(v.lower())
    
    return unique


def _mmss(seconds: float) -> str:
    """Convert seconds to MM:SS format"""
    s = int(seconds)
    m = s // 60
    s = s % 60
    return f"{m:02d}:{s:02d}"


# =============================================
# STEP 6: TRANSCRIPT SNIPPETS
# =============================================
def fetch_transcript_snippets(video_id: str, terms: List[str], max_hits: int = 3) -> List[str]:
    """Fetch transcript snippets with timestamps"""
    terms_l = [t.lower() for t in terms if t]
    hits: List[str] = []
    
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
    except (TranscriptsDisabled, NoTranscriptFound, Exception):
        return hits
    
    for segment in transcript:
        text = segment.get("text", "")
        if not text:
            continue
        
        text_lower = text.lower()
        if any(term in text_lower for term in terms_l):
            timestamp = _mmss(segment.get("start", 0.0))
            hits.append(f"[{timestamp}] {text}")
            
            if len(hits) >= max_hits:
                break
    
    return hits


# =============================================
# STEP 5: FALLBACK SCANNING WITH YT_DLP
# =============================================
def yt_dlp_channel_search(channel_base_url: str, query: str, limit: int = 10, 
                          want_snippets: bool = True) -> str:
    """Fallback scanning using yt_dlp"""
    url = f"{channel_base_url}/videos"
    
    ydl_opts = {
        "quiet": True,
        "skip_download": True,
        "extract_flat": True,
        "playlistend": 100,
    }
    
    results_md: List[str] = []
    query_lower = query.lower()
    
    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            entries = info.get("entries", []) if isinstance(info, dict) else []
            
            for entry in entries:
                title = (entry.get("title") or "").strip()
                description = entry.get("description") or ""
                video_id = entry.get("id")
                
                if not video_id or not title:
                    continue
                
                searchable_text = f"{title}\n{description}".lower()
                query_variants = [query_lower] + [v.lower() for v in expand_query(query) if v.lower() != query_lower]
                
                if any(variant in searchable_text for variant in query_variants):
                    video_url = f"https://www.youtube.com/watch?v={video_id}"
                    result_md = f"- **{title}**\n  {video_url}"
                    
                    if want_snippets:
                        terms = expand_query(query)[:6]
                        snippets = fetch_transcript_snippets(video_id, terms, max_hits=3)
                        if snippets:
                            result_md += "\n  " + "\n  ".join(f"• {s}" for s in snippets)
                    
                    results_md.append(result_md)
                    
                    if len(results_md) >= limit:
                        break
        
        if not results_md:
            return f"No videos found matching '{query}' in this channel."
        
        return "🔍 **Search Results:**\n\n" + "\n\n".join(results_md)
    
    except Exception as e:
        return f"Error searching channel: {str(e)}"


# =============================================
# STEP 3: CUSTOM TOOL (NO QDRANT/RAG)
# =============================================
class SimpleYouTubeSearchArgs(BaseModel):
    """Arguments for YouTube search"""
    query: str = Field(..., description="Search query")


class SimpleYouTubeChannelTool(BaseTool):
    """
    STEP 3: Simple YouTube channel search tool WITHOUT Qdrant/RAG dependencies
    Uses yt_dlp directly for all searches
    """
    name: str = "search_youtube_channel"
    description: str = "Search videos in a YouTube channel by query with transcript snippets"
    args_schema: type[BaseModel] = SimpleYouTubeSearchArgs
    
    channel_url: str = Field(default="", description="YouTube channel URL")
    
    def __init__(self, channel_url: str, **kwargs):
        # Initialize with proper Pydantic fields
        super().__init__(channel_url=strip_videos_tab(channel_url), **kwargs)
    
    def _run(self, query: str, **kwargs) -> str:
        """Execute search using yt_dlp"""
        return yt_dlp_channel_search(
            self.channel_url,
            query,
            limit=10,
            want_snippets=True
        )


# =============================================
# STREAMLIT UI
# =============================================
st.title("🎬 CrewAI YouTube Blog Generator")
st.caption("⚡ Powered by Groq API • Fast & Free • Llama 3.3 70B")

with st.expander("📋 View Implementation Steps", expanded=False):
    st.markdown("""
    ### ✅ 13-Step Implementation (Groq Version):
    
    1. ✅ Streamlit app with sidebar
    2. ✅ YouTube /videos URL support
    3. ✅ Simple custom tool (NO Qdrant)
    4. ✅ Query expansion
    5. ✅ yt_dlp fallback scanning
    6. ✅ Transcript snippets
    7. ✅ Two agents (Researcher + Writer)
    8. ✅ Two tasks (Research + Blog)
    9. ✅ Sequential execution
    10. ✅ Saves to .md files
    11. ✅ Streamlit tabs display
    12. ✅ Download functionality
    13. ✅ Run with: streamlit run app.py
    
    **USING:** Groq API with Llama 3.3 70B (Fast & Free!)
    """)

with st.sidebar:
    st.header("⚙️ Configuration")
    
    st.subheader("📺 Step 2: Channel")
    channel_preset = st.selectbox(
        "Select Channel",
        options=list(PRESET_CHANNELS.keys()),
        index=0
    )
    
    if channel_preset == "Custom URL":
        channel_videos_url = st.text_input(
            "Enter /videos URL",
            placeholder="https://www.youtube.com/@channel/videos"
        )
    else:
        channel_videos_url = PRESET_CHANNELS[channel_preset]
        st.success(f"✅ {channel_preset}")
    
    st.divider()
    
    st.subheader("🤖 Groq Model")
    selected_model_name = st.selectbox(
        "Choose Model",
        options=list(GROQ_MODELS.keys()),
        index=0,
        help="Llama 3.3 70B recommended for quality"
    )
    model_name = GROQ_MODELS[selected_model_name]
    
    preset_key = st.radio(
        "Token Budget",
        options=list(TOKEN_PRESETS.keys()),
        index=2,
        help="Controls response length"
    )
    
    st.divider()
    
    st.subheader("✍️ Blog Style")
    blog_style = st.selectbox(
        "Writing Style",
        options=list(BLOG_STYLES.keys()),
        index=0
    )
    
    include_code = st.checkbox("Include code examples", value=True)
    
    st.divider()
    
    st.subheader("🔍 Search Settings")
    search_depth = st.slider("Search Depth", 1, 10, 5)
    expand_queries = st.checkbox("Query Expansion", value=True)
    max_variants = st.slider("Max Variants", 1, 10, 6)
    fallback_limit = st.slider("Result Limit", 1, 15, 8)
    fallback_snippets = st.checkbox("Transcript Snippets", value=True)

col1, col2 = st.columns([3, 1])
with col1:
    topic = st.text_input(
        "🎯 Blog Topic",
        value="What is Retrieval Augmented Generation (RAG)?",
        placeholder="Enter your topic here..."
    )
with col2:
    st.metric("Channel", channel_preset)

st.info("⚡ **Using Groq API:** Fast inference with Llama 3.3 70B • FREE tier available!", icon="🚀")

run_clicked = st.button("▶️ Execute 13-Step Workflow", type="primary", use_container_width=True)


# =============================================
# STEP 7: BUILD AGENTS
# =============================================
def build_agents(search_tool: SimpleYouTubeChannelTool, llm_obj: LLM, style: str):
    """Create two agents"""
    style_description = BLOG_STYLES[style]
    
    researcher = Agent(
        role="YouTube Research Specialist",
        goal="Find relevant videos about {topic} and extract comprehensive notes with timestamps",
        backstory=(
            "Expert researcher specializing in AI, Data Science, and technology content. "
            "You excel at finding relevant videos and extracting actionable insights."
        ),
        tools=[search_tool],
        verbose=True,
        llm=llm_obj,
    )

    writer = Agent(
        role="Technical Content Writer",
        goal=f"Write an engaging blog post about {{topic}} with a {style_description}",
        backstory=(
            f"Skilled technical writer who creates content with a {style_description}. "
            "You transform research into clear, well-structured blog posts with proper citations."
        ),
        tools=[search_tool],
        verbose=True,
        llm=llm_obj,
    )
    
    return researcher, writer


# =============================================
# STEP 8: BUILD TASKS
# =============================================
def build_tasks(researcher: Agent, writer: Agent, top_n: int, style: str, include_code: bool):
    """Create two tasks"""
    
    code_instruction = "Include code examples if available." if include_code else ""
    
    research_task = Task(
        description=(
            f"Search for videos about '{{topic}}' in the YouTube channel. "
            f"Analyze the top {top_n} most relevant results.\n\n"
            "For each video:\n"
            "1. Explain relevance to the topic\n"
            "2. Extract key points with timestamps\n"
            "3. Note code examples or demonstrations\n"
            "4. Identify learning outcomes"
        ),
        expected_output=(
            "A detailed research brief (4-6 paragraphs):\n"
            "- Video relevance overview\n"
            "- Key concepts with timestamps\n"
            "- Practical examples\n"
            "- Learning outcomes\n"
            "- Source URLs with titles"
        ),
        agent=researcher,
        output_file="research-brief.md",
    )

    write_task = Task(
        description=(
            f"Write a comprehensive blog post about '{{topic}}' using the research brief. "
            f"Use a {BLOG_STYLES[style]}. {code_instruction}\n\n"
            "Structure:\n"
            "1. Engaging introduction\n"
            "2. 4-6 sections with subheadings\n"
            "3. 2-3 paragraphs per section\n"
            "4. Practical examples\n"
            "5. Conclusion with takeaways\n"
            "6. Sources section"
        ),
        expected_output=(
            "Publication-ready Markdown blog (800-1500 words):\n"
            "- Compelling title\n"
            "- Clear structure\n"
            "- Engaging content\n"
            "- Proper citations\n"
            "- Sources section"
        ),
        agent=writer,
        output_file="blog-post.md",
    )

    return research_task, write_task


# =============================================
# STEP 9: EXECUTE CREW
# =============================================
def run_crew(channel_url: str):
    """Execute crew workflow"""
    try:
        # Initialize tool (NO Qdrant!)
        search_tool = SimpleYouTubeChannelTool(channel_url)
        llm_obj = make_llm(model_name, preset_key)

        # Build agents and tasks
        researcher, writer = build_agents(search_tool, llm_obj, blog_style)
        research_task, write_task = build_tasks(researcher, writer, search_depth, blog_style, include_code)

        # Create crew
        crew = Crew(
            agents=[researcher, writer],
            tasks=[research_task, write_task],
            process=Process.sequential,
            verbose=True,
        )

        # Execute
        with st.spinner(f"🤖 Running with Groq ({selected_model_name})... 1-2 minutes"):
            result = crew.kickoff(inputs={"topic": topic})
            return result
    
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        if "rate limit" in str(e).lower():
            st.warning(
                "⚠️ **Rate Limit Hit**\n\n"
                "Groq free tier limits:\n"
                "- 30 requests/minute\n"
                "- 14,400 requests/day\n\n"
                "Wait a moment and try again!"
            )
        raise


# =============================================
# STEP 11 & 12: DISPLAY AND DOWNLOAD
# =============================================
if run_clicked:
    if not channel_videos_url:
        st.error("❌ Please select a channel!")
    else:
        try:
            videos_url = require_videos_url(channel_videos_url)
            
            start_time = datetime.now()
            final_output = run_crew(videos_url)
            elapsed = (datetime.now() - start_time).total_seconds()

            st.success(f"✅ Completed in {elapsed:.1f}s with Groq!")
            st.balloons()
            
            # Read files
            brief_text = None
            blog_text = None
            
            if os.path.exists("research-brief.md"):
                with open("research-brief.md", "r", encoding="utf-8") as f:
                    brief_text = f.read()
            
            if os.path.exists("blog-post.md"):
                with open("blog-post.md", "r", encoding="utf-8") as f:
                    blog_text = f.read()

            # Display in tabs
            tab1, tab2, tab3 = st.tabs(["📝 Blog Post", "🔍 Research Brief", "⚙️ Config"])

            with tab1:
                if blog_text:
                    st.markdown(blog_text)
                    st.download_button(
                        "⬇️ Download Blog",
                        blog_text,
                        "blog-post.md",
                        "text/markdown",
                        use_container_width=True
                    )
                    st.metric("Word Count", len(blog_text.split()))
                else:
                    st.warning("⚠️ blog-post.md not found")

            with tab2:
                if brief_text:
                    st.markdown(brief_text)
                    st.download_button(
                        "⬇️ Download Brief",
                        brief_text,
                        "research-brief.md",
                        "text/markdown",
                        use_container_width=True
                    )
                else:
                    st.warning("⚠️ research-brief.md not found")

            with tab3:
                st.subheader("Configuration")
                config = {
                    "API": "Groq",
                    "Model": selected_model_name,
                    "Channel": channel_preset,
                    "Style": blog_style,
                    "Search Depth": search_depth,
                    "Execution Time": f"{elapsed:.1f}s",
                }
                for k, v in config.items():
                    st.text(f"{k}: {v}")
                
                st.divider()
                st.success("⚡ Groq is FAST! Much faster than OpenAI for similar quality.")

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.exception(e)

# Footer
st.divider()
st.caption("🎬 CrewAI YouTube Blog Generator v3.0 (Groq Edition) | ⚡ Fast & Free | Made with ❤️")