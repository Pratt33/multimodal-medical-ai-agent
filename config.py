"""Configuration for the Multi-Agent Medical Chatbot."""

import os

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_BASE_URL = "https://models.inference.ai.azure.com"
GITHUB_MODEL = "gpt-4o-mini"

rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.12,
    check_every_n_seconds=0.5,
    max_bucket_size=5,
)

llm = ChatOpenAI(
    model=GITHUB_MODEL,
    temperature=0,
    api_key=GITHUB_TOKEN,
    base_url=GITHUB_BASE_URL,
    rate_limiter=rate_limiter,
)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

class AgentDecisoinConfig:
    def __init__(self):
        self.llm = llm

class ConversationConfig:
    def __init__(self):
        self.llm = llm

class WebSearchConfig:
    def __init__(self):
        self.llm = llm
        self.context_limit = 20     # include last 20 messsages (10 Q&A pairs) in history

class RAGConfig:
    def __init__(self):
        self.vector_db_type = "qdrant"
        self.embedding_dim = 768
        self.distance_metric = "Cosine"  # Add this with a default value
        self.use_local = True  # Add this with a default value
        self.local_path = "./data/qdrant_db"  # Add this with a default value
        self.url = os.getenv("QDRANT_URL")
        self.api_key = os.getenv("QDRANT_API_KEY")
        self.collection_name = "medical_assistance_rag"  # Ensure a valid name
        self.chunk_size = 512  # Modify based on documents and performance
        self.chunk_overlap = 50  # Modify based on documents and performance
        self.processed_docs_dir = "./data/processed"  # Set a default value
        self.embedding_model = embeddings
        self.llm = llm
        self.top_k = 5
        self.similarity_threshold = 0.75
        self.huggingface_token = os.getenv("HUGGINGFACE_TOKEN")

        self.chunking_strategy = "hybrid" # Options: semantic, sliding_window, recursive, hybrid

        self.reranker_model = "cross-encoder/ms-marco-TinyBERT-L-6"
        self.reranker_top_k = 5

        self.max_context_length = 8192  # ADD THIS LINE (Change based on your need) # 1024 proved to be too low and caused issue (retrieved content length > context length = no context added) in formatting context in response_generator code
        self.response_format_instructions = """Instructions:
        1. Answer the query based ONLY on the information provided in the context.
        2. If the context doesn't contain relevant information to answer the query, reply with exactly: "I don't have enough information to answer this question based on the provided context."
        3. Do not use prior knowledge not contained in the context.
        4. Format the FULL answer as GitHub-flavored Markdown (the UI renders Markdown the same way as web-search replies).
           - Start with a short introductory line or paragraph.
           - Use ## headings for major sections (e.g. "## Overview", "## Key findings").
           - Use **bold** for important medical terms and short emphasis (like **MRI**, **CNN**).
           - Use bullet lists (-) or numbered lists (1.) for findings, steps, or comparisons — not long unbroken prose.
           - Prefer short paragraphs (2–4 sentences each).
        5. If you cite specific claims from the context, add a "## Sources" section at the end with the source titles or filenames from the context only (do not invent references).
        6. Be concise, accurate, and use professional clinical language."""  # ADD THIS LINE
        self.include_sources = True  # ADD THIS LINE
        self.metrics_save_path = "./logs/rag_metrics.json"  # ADD THIS LINE

        # ADJUST ACCORDING TO ASSISTANT'S BEHAVIOUR BASED ON THE DATA INGESTED:
        self.min_retrieval_confidence = 0.8  #the auto routing from RAG agent to WEB_SEARCH agent is dependent on this value

        self.context_limit = 20     # include last 20 messsages (10 Q&A pairs) in history

class MedicalCVConfig:
    def __init__(self):
        self.chest_xray_model_path = "./agents/image_analysis_agent/chest_xray_agent/models/chest_xray_nih_densenet121.pt"
        self.brain_tumor_model_path   = "./agents/image_analysis_agent/brain_tumor_agent/models/brain_tumor_efficientnet.h5"
        self.brain_tumor_classes_path = "./agents/image_analysis_agent/brain_tumor_agent/models/brain_tumor_classes.json"
        self.skin_lesion_model_path = "./agents/image_analysis_agent/skin_lesion_agent/models/checkpointN25_.pth.tar"
        self.skin_lesion_segmentation_output_path = "./uploads/skin_lesion_output/segmentation_plot.png"
        self.llm = llm

class APIConfig:
    def __init__(self):
        self.host = "0.0.0.0"
        self.port = 8000
        self.debug = True
        self.rate_limit = 10
        self.max_image_upload_size = 5  # 1 MB max upload

class SpeechConfig:
    def __init__(self):
        # self.tts_voice_id = "EXAVITQu4vr4xnSDxMaL"
        # self.tts_stability = 0.5
        # self.tts_similarity_boost = 0.8
        # self.stt_model = "whisper-1"
        # self.stt_language = "en"
        self.eleven_labs_api_key = os.getenv("ELEVEN_LABS_API_KEY")  # Replace with your actual key
        self.eleven_labs_voice_id = os.getenv("ELEVEN_LABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")
        self.eleven_labs_tts_model = os.getenv("ELEVEN_LABS_TTS_MODEL", "eleven_flash_v2_5")

class ValidationConfig:
    def __init__(self):
        self.require_validation = {
            "CONVERSATION_AGENT": False,
            "RAG_AGENT": False,
            "WEB_SEARCH_AGENT": False,
            "BRAIN_TUMOR_AGENT": True,
            "CHEST_XRAY_AGENT": True,
            "SKIN_LESION_AGENT": True
        }
        self.validation_timeout = 300
        self.default_action = "reject"

class UIConfig:
    def __init__(self):
        self.theme = "light"
        # self.max_chat_history = 50
        self.enable_speech = True
        self.enable_image_upload = True

class Config:
    def __init__(self):
        self.agent_decision = AgentDecisoinConfig()
        self.conversation = ConversationConfig()
        self.rag = RAGConfig()
        self.medical_cv = MedicalCVConfig()
        self.web_search = WebSearchConfig()
        self.api = APIConfig()
        self.speech = SpeechConfig()
        self.validation = ValidationConfig()
        self.ui = UIConfig()
        self.eleven_labs_api_key = os.getenv("ELEVEN_LABS_API_KEY")
        self.tavily_api_key = os.getenv("TAVILY_API_KEY")
        self.max_conversation_history = 40  # storing 20 sets of QnA in history, history is truncated based on this value

# # Example usage
# config = Config()