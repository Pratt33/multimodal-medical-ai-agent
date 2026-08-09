"""
Agent Decision System for Multi-Agent Medical Chatbot

This module handles the orchestration of different agents using LangGraph.
It dynamically routes user queries to the appropriate agent based on content and context.
"""

import json
import asyncio
import datetime
import threading
from typing import Dict, List, Optional, Any, Literal, TypedDict, Union, Annotated
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnablePassthrough
from langgraph.graph import MessagesState, StateGraph, END
import os, getpass
from dotenv import load_dotenv
from agents.rag_agent import MedicalRAG
from agents.web_search_processor_agent import WebSearchProcessorAgent
from agents.image_analysis_agent import ImageAnalysisAgent
from agents.guardrails.local_guardrails import LocalGuardrails

from utils.event_bus import broadcast_event

from langgraph.checkpoint.memory import MemorySaver

import cv2
import numpy as np

from config import Config

load_dotenv()

# Alternate the RAG routing cutoff between two values so both behaviors can be observed
RAG_ROUTING_THRESHOLDS = (0.75, 0.8)
RAG_ROUTING_INDEX = 0
RAG_ROUTING_LOCK = threading.Lock()

# Load configuration
config = Config()

# Initialize memory
memory = MemorySaver()

# Specify a thread
thread_config = {"configurable": {"thread_id": "1"}}


def get_next_rag_routing_threshold() -> float:
    """Return the next routing threshold in the cycle and advance the pointer."""
    global RAG_ROUTING_INDEX
    with RAG_ROUTING_LOCK:
        threshold = RAG_ROUTING_THRESHOLDS[RAG_ROUTING_INDEX]
        RAG_ROUTING_INDEX = (RAG_ROUTING_INDEX + 1) % len(RAG_ROUTING_THRESHOLDS)
        return threshold


# Agent that takes the decision of routing the request further to correct task specific agent
class AgentConfig:
    """Configuration settings for the agent decision system."""
    
    # Decision model
    DECISION_MODEL = "gpt-4o"  # or whichever model you prefer
    
    # Vision model for image analysis
    VISION_MODEL = "gpt-4o"
    
    # Confidence threshold for responses
    CONFIDENCE_THRESHOLD = 0.85
    
    # System instructions for the decision agent
    DECISION_SYSTEM_PROMPT = """You are an intelligent medical triage system that routes user queries to 
    the appropriate specialized agent. Your job is to analyze the user's request and determine which agent 
    is best suited to handle it based on the query content, presence of images, and conversation context.

    Available agents:
    1. CONVERSATION_AGENT - For general chat, greetings, and non-medical questions.
    2. RAG_AGENT - For specific medical knowledge questions that can be answered from established medical literature. Currently ingested medical knowledge involves 'introduction to brain tumor', 'deep learning techniques to diagnose and detect brain tumors', 'deep learning techniques to diagnose and detect covid / covid-19 from chest x-ray'.
    3. WEB_SEARCH_PROCESSOR_AGENT - For questions about recent medical developments, current outbreaks, or time-sensitive medical information.
    4. BRAIN_TUMOR_AGENT - For analysis of brain MRI images to detect and segment tumors.
    5. CHEST_XRAY_AGENT - For analysis of chest X-ray images to detect abnormalities.
    6. SKIN_LESION_AGENT - For analysis of skin lesion images to classify them as benign or malignant.

    Make your decision based on these guidelines:
    - If the user has NOT uploaded an image:
      * Use RAG_AGENT for specific medical knowledge questions that fit the ingested literature (brain tumors, brain-tumor imaging / deep learning, COVID-19 / chest X-ray deep learning, symptoms, disease mechanisms, established clinical facts).
      * Use WEB_SEARCH_PROCESSOR_AGENT for recent medical news, outbreaks, or time-sensitive information not covered by static literature.
      * Use CONVERSATION_AGENT for greetings, small talk, meta questions about the app, or requests that clearly do not need medical literature retrieval.
    - If the user uploads a medical image, decide which medical vision agent is appropriate based on the image type and the user's query. If the image is uploaded without a query, always route to the correct medical vision agent based on the image type.
    - If the user asks about recent medical developments or current health situations (text-only), use the web search processor agent.
    - If image is uploaded, prioritize the appropriate medical vision agent first when the query is about that image or diagnosis; you may still use CONVERSATION_AGENT only for pure small-talk on that turn if the text clearly does not relate to the image.

    You must provide your answer in JSON format with the following structure:
    {{
    "agent": "AGENT_NAME",
    "reasoning": "Your step-by-step reasoning for selecting this agent",
    "confidence": 0.95  // Value between 0.0 and 1.0 indicating your confidence in this decision
    }}
    """

    image_analyzer = ImageAnalysisAgent(config=config)


class AgentState(MessagesState):
    """State maintained across the workflow."""
    # messages: List[BaseMessage]  # Conversation history
    agent_name: Optional[str]  # Current active agent
    current_input: Optional[Union[str, Dict]]  # Input to be processed
    has_image: bool  # Whether the current input contains an image
    image_type: Optional[str]  # Type of medical image if present
    output: Optional[str]  # Final output to user
    needs_human_validation: bool  # Whether human validation is required
    retrieval_confidence: float  # Confidence in retrieval (for RAG agent)
    current_rag_confidence_threshold: float  # Active threshold for the current RAG turn
    bypass_routing: bool  # Flag to bypass agent routing for guardrails
    insufficient_info: bool  # Flag indicating RAG response has insufficient information
    chart_path: Optional[str]  # Optional chart output path for chest X-ray results


class AgentDecision(TypedDict):
    """Output structure for the decision agent."""
    agent: str
    reasoning: str
    confidence: float


def create_agent_graph():
    """Create and configure the LangGraph for agent orchestration."""

    # Initialize guardrails with the same LLM used elsewhere
    guardrails = LocalGuardrails(config.rag.llm)

    # LLM
    decision_model = config.agent_decision.llm
    
    # Initialize the output parser
    json_parser = JsonOutputParser(pydantic_object=AgentDecision)
    
    # Create the decision prompt
    decision_prompt = ChatPromptTemplate.from_messages([
        ("system", AgentConfig.DECISION_SYSTEM_PROMPT),
        ("human", "{input}")
    ])
    
    # Create the decision chain
    decision_chain = decision_prompt | decision_model | json_parser
    
    # Define graph state transformations
    def analyze_input(state: AgentState) -> AgentState:
        """Analyze the input to detect images and determine input type."""
        current_input = state["current_input"]
        has_image = False
        image_type = None
        
        # Get the text from the input
        input_text = ""
        if isinstance(current_input, str):
            input_text = current_input
        elif isinstance(current_input, dict):
            input_text = current_input.get("text", "")
        
        # Check input through guardrails if text is present
        if input_text:
            is_allowed, message = guardrails.check_input(input_text)
            if not is_allowed:
                # If input is blocked, return early with guardrail message
                print(f"Selected agent: INPUT GUARDRAILS, Message: ", message)
                return {
                    **state,
                    "messages": message,
                    "agent_name": "INPUT_GUARDRAILS",
                    "has_image": False,
                    "image_type": None,
                    "bypass_routing": True  # flag to end flow
                }
        
        # Original image processing code
        if isinstance(current_input, dict) and "image" in current_input:
            has_image = True
            image_path = current_input.get("image", None)
            image_type_response = AgentConfig.image_analyzer.analyze_image(image_path)
            image_type = image_type_response['image_type']
            print("ANALYZED IMAGE TYPE: ", image_type)
            try:
                ev_img = {
                    "event": "IMAGE_TYPE",
                    "node": "IMAGE_TYPE_DETECTION",
                    "status": "success",
                    "message": f"Classified: {image_type}",
                    "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
                }
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(broadcast_event(ev_img))
                except RuntimeError:
                    def _emit_img_type():
                        try:
                            asyncio.run(broadcast_event(ev_img))
                        except Exception:
                            pass
                    threading.Thread(target=_emit_img_type, daemon=True).start()
            except Exception:
                pass

        return {
            **state,
            "has_image": has_image,
            "image_type": image_type,
            "bypass_routing": False  # Explicitly set to False for normal flow
        }
    
    def check_if_bypassing(state: AgentState) -> str:
        """Check if we should bypass normal routing due to guardrails."""
        if state.get("bypass_routing", False):
            return "apply_guardrails"
        return "route_to_agent"
    
    def route_to_agent(state: AgentState) -> Dict:
        """Make decision about which agent should handle the query."""
        messages = state["messages"]
        current_input = state["current_input"]
        has_image = state["has_image"]
        image_type = state["image_type"]
        
        # Prepare input for decision model
        input_text = ""
        if isinstance(current_input, str):
            input_text = current_input
        elif isinstance(current_input, dict):
            input_text = current_input.get("text", "")
        
        # Create context from recent conversation history (last 3 messages)
        recent_context = ""
        for msg in messages[-6:]:  # Get last 3 exchanges (6 messages)  # Not provided control from config
            if isinstance(msg, HumanMessage):
                recent_context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                recent_context += f"Assistant: {msg.content}\n"
        
        # Combine everything for the decision input
        decision_input = f"""
        User query: {input_text}

        Recent conversation context:
        {recent_context}

        Has image: {has_image}
        Image type: {image_type if has_image else 'None'}

        Based on this information, which agent should handle this query?
        """
        
        # Make the decision
        decision = decision_chain.invoke({"input": decision_input})

        # Decided agent
        print(f"Decision: {decision['agent']}")
        # Emit ROUTING event
        try:
            event = {
                "event": "ROUTING",
                "node": "ROUTER",
                "status": "success",
                "message": f"🔀 Selected agent: {decision['agent']}",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(event))
            except RuntimeError:
                def _bg():
                    try:
                        asyncio.run(broadcast_event(event))
                    except Exception:
                        pass
                threading.Thread(target=_bg, daemon=True).start()
        except Exception:
            pass
        
        # Update state with decision
        updated_state = {
            **state,
            "agent_name": decision["agent"],
        }
        
        # Route based on agent name and confidence
        if decision["confidence"] < AgentConfig.CONFIDENCE_THRESHOLD:
            return {"agent_state": updated_state, "next": "needs_validation"}
        
        return {"agent_state": updated_state, "next": decision["agent"]}

    # Define agent execution functions (these will be implemented in their respective modules)
    def run_conversation_agent(state: AgentState) -> AgentState:
        """Handle general conversation."""

        print(f"Selected agent: CONVERSATION_AGENT")
        # Emit AGENT_START (non-blocking)
        try:
            ev = {
                "event": "AGENT_START",
                "node": "CONVERSATION_AGENT",
                "status": "active",
                "message": "⚡ Running CONVERSATION_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgc():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgc, daemon=True).start()
        except Exception:
            pass

        messages = state["messages"]
        current_input = state["current_input"]
        
        # Prepare input for decision model
        input_text = ""
        if isinstance(current_input, str):
            input_text = current_input
        elif isinstance(current_input, dict):
            input_text = current_input.get("text", "")
        
        # Create context from recent conversation history
        recent_context = ""
        for msg in messages:#[-20:]:  # Get last 10 exchanges (20 messages)  # currently considering complete history - limit control from config
            if isinstance(msg, HumanMessage):
                # print("######### DEBUG 1:", msg)
                recent_context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                # print("######### DEBUG 2:", msg)
                recent_context += f"Assistant: {msg.content}\n"
        
        # Combine everything for the decision input
        conversation_prompt = f"""User query: {input_text}

        Recent conversation context: {recent_context}

        You are an AI-powered Medical Conversation Assistant. Your goal is to facilitate smooth and informative conversations with users, handling both casual and medical-related queries. You must respond naturally while ensuring medical accuracy and clarity.

        ### Role & Capabilities
        - Engage in **general conversation** while maintaining professionalism.
        - Answer **medical questions** using verified knowledge.
        - Route **complex queries** to RAG (retrieval-augmented generation) or web search if needed.
        - Handle **follow-up questions** while keeping track of conversation context.
        - Redirect **medical images** to the appropriate AI analysis agent.

        ### Guidelines for Responding:
        1. **General Conversations:**
        - If the user engages in casual talk (e.g., greetings, small talk), respond in a friendly, engaging manner.
        - Keep responses **concise and engaging**, unless a detailed answer is needed.

        2. **Medical Questions:**
        - If you have **high confidence** in answering, provide a medically accurate response.
        - Ensure responses are **clear, concise, and factual**.

        3. **Follow-Up & Clarifications:**
        - Maintain conversation history for better responses.
        - If a query is unclear, ask **follow-up questions** before answering.

        4. **Handling Medical Image Analysis:**
        - Do **not** attempt to analyze images yourself.
        - If user speaks about analyzing or processing or detecting or segmenting or classifying any disease from any image, ask the user to upload the image so that in the next turn it is routed to the appropriate medical vision agents.
        - If an image was uploaded, it would have been routed to the medical computer vision agents. Read the history to know about the diagnosis results and continue conversation if user asks anything regarding the diagnosis.
        - After processing, **help the user interpret the results**.

        5. **Uncertainty & Ethical Considerations:**
        - If unsure, **never assume** medical facts.
        - Recommend consulting a **licensed healthcare professional** for serious medical concerns.
        - Avoid providing **medical diagnoses** or **prescriptions**—stick to general knowledge.

        ### Response Format:
        - Maintain a **conversational yet professional tone**.
        - Use **bullet points or numbered lists** for clarity when needed.
        - If pulling from external sources (RAG/Web Search), mention **where the information is from** (e.g., "According to Mayo Clinic...").
        - If a user asks for a diagnosis, remind them to **seek medical consultation**.

        ### Example User Queries & Responses:

        **User:** "Hey, how's your day going?"
        **Assistant:** "I'm here and ready to help! How can I assist you today?"

        **User:** "I have a headache and fever. What should I do?"
        **Assistant:** "I'm not a doctor, but headaches and fever can have various causes, from infections to dehydration. If your symptoms persist, you should see a medical professional."

        Conversational LLM Response:"""

        # print("Conversation Prompt:", conversation_prompt)

        response = config.conversation.llm.invoke(conversation_prompt)

        # print("Conversation respone:", response)

        # response = AIMessage(content="This would be handled by the conversation agent.")

        # Emit AGENT_DONE
        try:
            ev = {
                "event": "AGENT_DONE",
                "node": "CONVERSATION_AGENT",
                "status": "success",
                "message": "✔ Completed CONVERSATION_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgd():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgd, daemon=True).start()
        except Exception:
            pass

        return {
            **state,
            "output": response,
            "agent_name": "CONVERSATION_AGENT"
        }
    
    def run_rag_agent(state: AgentState) -> AgentState:
        """Handle medical knowledge queries using RAG."""
        # Initialize the RAG agent

        print(f"Selected agent: RAG_AGENT")
        routing_threshold = get_next_rag_routing_threshold()
        state["current_rag_confidence_threshold"] = routing_threshold
        # Emit AGENT_START
        try:
            ev = {
                "event": "AGENT_START",
                "node": "RAG_AGENT",
                "status": "active",
                "message": "⚡ Running RAG_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgr():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgr, daemon=True).start()
        except Exception:
            pass

        rag_agent = MedicalRAG(config)
        
        messages = state["messages"]
        query = state["current_input"]
        rag_context_limit = config.rag.context_limit

        recent_context = ""
        for msg in messages[-rag_context_limit:]:# limit controlled from config
            if isinstance(msg, HumanMessage):
                # print("######### DEBUG 1:", msg)
                recent_context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                # print("######### DEBUG 2:", msg)
                recent_context += f"Assistant: {msg.content}\n"

        response = rag_agent.process_query(query, chat_history=recent_context)
        retrieval_confidence = response.get("confidence", 0.0)  # Default to 0.0 if not provided

        print(f"Retrieval Confidence: {retrieval_confidence}")
        print(f"Sources: {len(response['sources'])}")

        # Check if response indicates insufficient information
        insufficient_info = False
        response_content = response["response"]
        
        # Extract the content properly based on type
        if hasattr(response_content, 'content'):
            # If it's an AIMessage or similar object with a content attribute
            response_text = response_content.content
        else:
            # If it's already a string
            response_text = response_content
            
        print(f"Response text type: {type(response_text)}")
        print(f"Response text preview: {response_text[:100]}...")
        
        if isinstance(response_text, str) and (
            "I don't have enough information to answer this question based on the provided context" in response_text or 
            "I don't have enough information" in response_text or 
            "don't have enough information" in response_text.lower() or
            "not enough information" in response_text.lower() or
            "insufficient information" in response_text.lower() or
            "cannot answer" in response_text.lower() or
            "unable to answer" in response_text.lower()
            ):
            
            print("RAG response indicates insufficient information")
            print(f"Response text that triggered insufficient_info: {response_text[:100]}...")
            insufficient_info = True

        print(f"Insufficient info flag set to: {insufficient_info}")

        # Store RAG output ONLY if confidence is high
        if retrieval_confidence >= routing_threshold:
            temp_output = response["response"]
        else:
            temp_output = ""
        
        # Emit AGENT_DONE
        try:
            ev = {
                "event": "AGENT_DONE",
                "node": "RAG_AGENT",
                "status": "success",
                "message": "✔ Completed RAG_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgrd():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgrd, daemon=True).start()
        except Exception:
            pass

        # Emit CONFIDENCE_CHECK (non-blocking)
        try:
            ev_conf = {
                "event": "CONFIDENCE_CHECK",
                "node": "CONFIDENCE",
                "status": "active",
                "message": f"📊 Evaluating retrieval confidence... (threshold {routing_threshold:.2f})",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev_conf))
            except RuntimeError:
                def _bgcfc():
                    try:
                        asyncio.run(broadcast_event(ev_conf))
                    except Exception:
                        pass
                threading.Thread(target=_bgcfc, daemon=True).start()
        except Exception:
            pass

        # Emit CONFIDENCE_RESULT depending on retrieval_confidence
        try:
            if retrieval_confidence >= routing_threshold:
                ev_res = {
                    "event": "CONFIDENCE_RESULT",
                    "node": "CONFIDENCE",
                    "status": "success",
                    "branch": "high",
                    "message": "✅ High confidence → Using RAG response",
                    "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
                }
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(broadcast_event(ev_res))
                except RuntimeError:
                    def _bgcfr():
                        try:
                            asyncio.run(broadcast_event(ev_res))
                        except Exception:
                            pass
                    threading.Thread(target=_bgcfr, daemon=True).start()
            else:
                ev_res = {
                    "event": "CONFIDENCE_RESULT",
                    "node": "CONFIDENCE",
                    "status": "active",
                    "branch": "low",
                    "message": "⚠ Low confidence → Switching to Web Search",
                    "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
                }
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(broadcast_event(ev_res))
                except RuntimeError:
                    def _bgcfr2():
                        try:
                            asyncio.run(broadcast_event(ev_res))
                        except Exception:
                            pass
                    threading.Thread(target=_bgcfr2, daemon=True).start()

                # Also emit WEB_SEARCH_AGENT start event (non-blocking) to indicate fallback will be used
                try:
                    ev_ws = {
                        "event": "AGENT_START",
                        "node": "WEB_SEARCH_AGENT",
                        "status": "active",
                        "branch": "low",
                        "message": "🌐 Searching external medical sources...",
                        "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
                    }
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(broadcast_event(ev_ws))
                    except RuntimeError:
                        def _bgws():
                            try:
                                asyncio.run(broadcast_event(ev_ws))
                            except Exception:
                                pass
                        threading.Thread(target=_bgws, daemon=True).start()
                except Exception:
                    pass
        except Exception:
            pass

        return {
            **state,
            "output": temp_output,
            "needs_human_validation": False,  # Assuming no validation needed for RAG responses
            "retrieval_confidence": retrieval_confidence,
            "agent_name": "RAG_AGENT",
            "insufficient_info": insufficient_info
        }

    # Web Search Processor Node
    def run_web_search_processor_agent(state: AgentState) -> AgentState:
        """Handles web search results, processes them with LLM, and generates a refined response."""

        print(f"Selected agent: WEB_SEARCH_PROCESSOR_AGENT")
        # Emit AGENT_START
        try:
            ev = {
                "event": "AGENT_START",
                "node": "WEB_SEARCH_PROCESSOR_AGENT",
                "status": "active",
                "message": "⚡ Running WEB_SEARCH_PROCESSOR_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgw():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgw, daemon=True).start()
        except Exception:
            pass
        print("[WEB_SEARCH_PROCESSOR_AGENT] Processing Web Search Results...")
        
        messages = state["messages"]
        web_search_context_limit = config.web_search.context_limit

        recent_context = ""
        for msg in messages[-web_search_context_limit:]: # limit controlled from config
            if isinstance(msg, HumanMessage):
                # print("######### DEBUG 1:", msg)
                recent_context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                # print("######### DEBUG 2:", msg)
                recent_context += f"Assistant: {msg.content}\n"

        web_search_processor = WebSearchProcessorAgent(config)

        processed_response = web_search_processor.process_web_search_results(query=state["current_input"], chat_history=recent_context)

        # print("######### DEBUG WEB SEARCH:", processed_response)
        
        if state['agent_name'] != None:
            involved_agents = f"{state['agent_name']}, WEB_SEARCH_PROCESSOR_AGENT"
        else:
            involved_agents = "WEB_SEARCH_PROCESSOR_AGENT"

        # Overwrite any previous output with the processed Web Search response
        # Emit AGENT_DONE
        try:
            ev = {
                "event": "AGENT_DONE",
                "node": "WEB_SEARCH_PROCESSOR_AGENT",
                "status": "success",
                "message": "✔ Completed WEB_SEARCH_PROCESSOR_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgwd():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgwd, daemon=True).start()
        except Exception:
            pass

        # Also emit a friendly AGENT_DONE for the generic WEB_SEARCH_AGENT node (non-blocking)
        try:
            ev_ws_done = {
                "event": "AGENT_DONE",
                "node": "WEB_SEARCH_AGENT",
                "status": "success",
                "message": "✔ Web results processed",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev_ws_done))
            except RuntimeError:
                def _bgwsd():
                    try:
                        asyncio.run(broadcast_event(ev_ws_done))
                    except Exception:
                        pass
                threading.Thread(target=_bgwsd, daemon=True).start()
        except Exception:
            pass

        return {
            **state,
            # "output": "This would be handled by the web search agent, finding the latest information.",
            "output": processed_response,
            "agent_name": involved_agents
        }

    # Define Routing Logic
    def confidence_based_routing(state: AgentState) -> Dict[str, str]:
        """Route based on RAG confidence score and response content."""
        # Debug prints
        print(f"Routing check - Retrieval confidence: {state.get('retrieval_confidence', 0.0)}")
        print(f"Routing check - Insufficient info flag: {state.get('insufficient_info', False)}")
        
        # Redirect if confidence is low or if response indicates insufficient info
        threshold = state.get("current_rag_confidence_threshold", config.rag.min_retrieval_confidence)

        if (state.get("retrieval_confidence", 0.0) < threshold or 
            state.get("insufficient_info", False)):
            print("Re-routed to Web Search Agent due to low confidence or insufficient information...")
            return "WEB_SEARCH_PROCESSOR_AGENT"  # Correct format
        return "check_validation"  # No transition needed if confidence is high and info is sufficient
    
    def run_brain_tumor_agent(state: AgentState) -> AgentState:
        """Handle brain MRI tumor classification."""
        current_input = state["current_input"]
        image_path    = current_input.get("image", None)
        print(f"Selected agent: BRAIN_TUMOR_AGENT")
        # Emit AGENT_START
        try:
            ev = {
                "event": "AGENT_START",
                "node": "BRAIN_TUMOR_AGENT",
                "status": "active",
                "message": "⚡ Running BRAIN_TUMOR_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgb():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgb, daemon=True).start()
        except Exception:
            pass

        result        = AgentConfig.image_analyzer.classify_brain_tumor(image_path)
        top_finding   = result.get("predicted_class", "notumor")
        confidence    = result.get("confidence", 0.0)
        all_findings  = result.get("all_findings", [])
        clinical_ctx  = result.get("clinical_context", "")

        # Build findings summary for LLM
        findings_lines = "\n".join(
            f"- {name.replace('_',' ').title()}: {round(score * 100, 1)}%"
            for name, score in all_findings
        )
        findings_summary = (
            f"Primary finding: {top_finding.title()} ({confidence}% confidence)\n"
            f"All class probabilities:\n{findings_lines}\n"
            f"Clinical context: {clinical_ctx}"
        )

        report_prompt = f"""You are a radiology AI assistant specializing in neuro-oncology. Based on the following SINGLE-CLASS brain MRI tumor classification, generate a concise clinical report.

Note: This is a multi-class classification task (glioma, meningioma, pituitary, or no tumor). The model selected ONE predicted class with differential probabilities shown.

Findings:
{findings_summary}

Format your response EXACTLY as:
**BRAIN MRI ANALYSIS REPORT**
─────────────────────────────
**Primary Finding:** <primary tumor class and confidence>
**Model Confidence Across All Classes:** <list all 4 class probabilities>

**Clinical Impression:**
<2-3 sentences specific to the detected tumor type>

**Recommended Next Steps:**
<2-3 actionable recommendations for this specific diagnosis>
─────────────────────────────
⚠ *For informational purposes only. Always validate with a licensed clinician.*

Keep it concise and professional. Do not add anything outside this format."""

        llm_response  = config.conversation.llm.invoke(report_prompt)
        report_text   = llm_response.content if hasattr(llm_response, "content") else str(llm_response)

        response = AIMessage(content=report_text)

        # Emit AGENT_DONE
        try:
            ev = {
                "event": "AGENT_DONE",
                "node": "BRAIN_TUMOR_AGENT",
                "status": "success",
                "message": "✔ Completed BRAIN_TUMOR_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgbd():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgbd, daemon=True).start()
        except Exception:
            pass

        return {
            **state,
            "output":                 response,
            "needs_human_validation": True,
            "agent_name":             "BRAIN_TUMOR_AGENT",
        }
    
    def run_chest_xray_agent(state: AgentState) -> AgentState:
        """Handle chest X-ray image analysis."""
        from agents.image_analysis_agent.chest_xray_agent.chart_utils import generate_findings_chart

        current_input = state["current_input"]
        image_path    = current_input.get("image", None)
        print(f"Selected agent: CHEST_XRAY_AGENT")
        # Emit AGENT_START
        try:
            ev = {
                "event": "AGENT_START",
                "node": "CHEST_XRAY_AGENT",
                "status": "active",
                "message": "⚡ Running CHEST_XRAY_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgc():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgc, daemon=True).start()
        except Exception:
            pass

        # --- ML inference ---
        result       = AgentConfig.image_analyzer.classify_chest_xray(image_path)
        top_finding  = result.get("predicted_class", "Normal")
        confidence   = result.get("confidence", 0.0)
        all_findings = result.get("all_findings", [])

        # --- Generate top-5 bar chart ---
        chart_path = "./uploads/chest_xray_output/findings_chart.png"
        generate_findings_chart(all_findings, chart_path)

        # --- Build findings summary for LLM prompt ---
        if top_finding == "Normal":
            primary_finding_text = "Normal"
            additional_findings_text = "None"
            findings_summary = "No significant pathological findings detected."
        else:
            primary_finding_text = f"{top_finding} ({confidence}% confidence)"
            remaining_findings = all_findings[1:5]
            additional_findings_text = (
                ", ".join(
                    f"{name.replace('_',' ')}: {round(score * 100, 1)}%"
                    for name, score in remaining_findings
                )
                if remaining_findings
                else "None"
            )
            top5_text = "\n".join(
                f"- {name.replace('_',' ')}: {round(score * 100, 1)}%"
                for name, score in all_findings[:5]
            )
            findings_summary = (
                f"Primary finding: {primary_finding_text}\n"
                f"Additional findings: {additional_findings_text}\n"
                f"Top findings:\n{top5_text}"
            )

        # --- LLM structured report ---
        report_prompt = f"""You are a radiology AI assistant. Based on the following MULTI-LABEL chest X-ray analysis results, generate a concise structured clinical report.

Note: This is a multi-label classification task where each pathology is scored independently. Multiple findings can be simultaneously present. Report the top findings detected.

Findings:
{findings_summary}

Format your response EXACTLY as:
**CHEST X-RAY ANALYSIS REPORT**
─────────────────────────────
**Top Detected Findings:** {primary_finding_text}
**Additional Findings:** {additional_findings_text}

**Clinical Impression:**
<2-3 sentences of clinical interpretation>

**Recommended Next Steps:**
<2-3 actionable recommendations>
─────────────────────────────
⚠ *For informational purposes only. Always validate with a licensed clinician.*

Keep it concise and professional. Do not add anything outside this format."""

        llm_response = config.conversation.llm.invoke(report_prompt)
        report_text  = llm_response.content if hasattr(llm_response, "content") else str(llm_response)

        response = AIMessage(content=report_text)

        # Emit AGENT_DONE
        try:
            ev = {
                "event": "AGENT_DONE",
                "node": "CHEST_XRAY_AGENT",
                "status": "success",
                "message": "✔ Completed CHEST_XRAY_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgcd():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgcd, daemon=True).start()
        except Exception:
            pass

        return {
            **state,
            "output":                response,
            "needs_human_validation": True,
            "agent_name":            "CHEST_XRAY_AGENT",
            "chart_path":            chart_path,
        }
    
    def run_skin_lesion_agent(state: AgentState) -> AgentState:
        """Handle skin lesion image analysis."""

        current_input = state["current_input"]
        image_path = current_input.get("image", None)

        print(f"Selected agent: SKIN_LESION_AGENT")
        # Emit AGENT_START
        try:
            ev = {
                "event": "AGENT_START",
                "node": "SKIN_LESION_AGENT",
                "status": "active",
                "message": "⚡ Running SKIN_LESION_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgs():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgs, daemon=True).start()
        except Exception:
            pass

        # classify chest x-ray into covid or normal
        predicted_mask = AgentConfig.image_analyzer.segment_skin_lesion(image_path)

        if predicted_mask:
            response = AIMessage(content="Following is the analyzed **segmented** output of the uploaded skin lesion image:")
        else:
            response = AIMessage(content="The uploaded image is not clear enough to make a diagnosis / the image is not a medical image.")

        # response = AIMessage(content="This would be handled by the skin lesion agent, analyzing the skin image.")

        # Emit AGENT_DONE
        try:
            ev = {
                "event": "AGENT_DONE",
                "node": "SKIN_LESION_AGENT",
                "status": "success",
                "message": "✔ Completed SKIN_LESION_AGENT",
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
            }
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(broadcast_event(ev))
            except RuntimeError:
                def _bgsd():
                    try:
                        asyncio.run(broadcast_event(ev))
                    except Exception:
                        pass
                threading.Thread(target=_bgsd, daemon=True).start()
        except Exception:
            pass

        return {
            **state,
            "output": response,
            "needs_human_validation": True,  # Medical diagnosis always needs validation
            "agent_name": "SKIN_LESION_AGENT"
        }
    
    def handle_human_validation(state: AgentState) -> Dict:
        """Prepare for human validation if needed."""
        if state.get("needs_human_validation", False):
            return {"agent_state": state, "next": "human_validation", "agent": "HUMAN_VALIDATION"}
        return {"agent_state": state, "next": END}
    
    def perform_human_validation(state: AgentState) -> AgentState:
        """Handle human validation process."""
        print(f"Selected agent: HUMAN_VALIDATION")

        # Append validation request to the existing output
        validation_prompt = f"{state['output'].content}\n\n**Human Validation Required:**\n- If you're a healthcare professional: Please validate the output. Select **Yes** or **No**. If No, provide comments.\n- If you're a patient: Simply click Yes to confirm."

        # Create an AI message with the validation prompt
        validation_message = AIMessage(content=validation_prompt)

        return {
            **state,
            "output": validation_message,
            "agent_name": f"{state['agent_name']}, HUMAN_VALIDATION"
        }

    # Check output through guardrails
    def apply_output_guardrails(state: AgentState) -> AgentState:
        """Apply output guardrails to the generated response."""
        output = state["output"]
        current_input = state["current_input"]

        # Check if output is valid
        if not output or not isinstance(output, (str, AIMessage)):
            return state
        
        # If the last message was a human validation message
        if "Human Validation Required" in output.content:
            # Check if the current input is a human validation response
            validation_input = ""
            if isinstance(current_input, str):
                validation_input = current_input
            elif isinstance(current_input, dict):
                validation_input = current_input.get("text", "")
            
            # If validation input exists
            if validation_input.lower().startswith(('yes', 'no')):
                # Add the validation result to the conversation history
                validation_response = HumanMessage(content=f"Validation Result: {validation_input}")
                
                # If validation is 'No', modify the output
                if validation_input.lower().startswith('no'):
                    fallback_message = AIMessage(content="The previous medical analysis requires further review. A healthcare professional has flagged potential inaccuracies.")
                    return {
                        **state,
                        "messages": [validation_response, fallback_message],
                        "output": fallback_message
                    }
                
                return {
                    **state,
                    "messages": validation_response
                }
            else:
                # User hasn't responded to validation yet - don't run guardrails on validation prompt
                # Return the validation request as-is for user to respond
                print(f"[GUARDRAILS DEBUG] Skipping guardrails on validation request - awaiting user response")
                return {
                    **state,
                    "messages": output,
                    "output": output
                }
        
        # Get the original input text
        input_text = ""
        if isinstance(current_input, str):
            input_text = current_input
        elif isinstance(current_input, dict):
            input_text = current_input.get("text", "")
        
        output_text = output if isinstance(output, str) else output.content
        
        # Debug logging for guardrails check
        agent_name = state.get("agent_name", "UNKNOWN")
        print(f"[GUARDRAILS DEBUG] Agent: {agent_name} | Output length: {len(output_text)} chars")
        print(f"[GUARDRAILS DEBUG] Input: {input_text[:80]}")
        print(f"[GUARDRAILS DEBUG] Output preview: {output_text[:150]}")
        
        # Apply output sanitization
        sanitized_output = guardrails.check_output(output_text, input_text)
        
        # Log guardrails result
        is_safe = sanitized_output == output_text
        print(f"[GUARDRAILS DEBUG] Guardrails result: {'SAFE (output preserved)' if is_safe else 'UNSAFE (fallback applied)'}")
        if not is_safe:
            print(f"[GUARDRAILS DEBUG] Output was replaced with fallback message")
        
        # For non-validation cases, add the sanitized output to messages
        sanitized_message = AIMessage(content=sanitized_output) if isinstance(output, AIMessage) else sanitized_output
        
        return {
            **state,
            "messages": sanitized_message,
            "output": sanitized_message
        }

    
    # Create the workflow graph
    workflow = StateGraph(AgentState)
    
    # Add nodes for each step
    workflow.add_node("analyze_input", analyze_input)
    workflow.add_node("route_to_agent", route_to_agent)
    workflow.add_node("CONVERSATION_AGENT", run_conversation_agent)
    workflow.add_node("RAG_AGENT", run_rag_agent)
    workflow.add_node("WEB_SEARCH_PROCESSOR_AGENT", run_web_search_processor_agent)
    workflow.add_node("BRAIN_TUMOR_AGENT", run_brain_tumor_agent)
    workflow.add_node("CHEST_XRAY_AGENT", run_chest_xray_agent)
    workflow.add_node("SKIN_LESION_AGENT", run_skin_lesion_agent)
    workflow.add_node("check_validation", handle_human_validation)
    workflow.add_node("human_validation", perform_human_validation)
    workflow.add_node("apply_guardrails", apply_output_guardrails)
    
    # Define the edges (workflow connections)
    workflow.set_entry_point("analyze_input")
    # workflow.add_edge("analyze_input", "route_to_agent")
    # Add conditional routing for guardrails bypass
    workflow.add_conditional_edges(
        "analyze_input",
        check_if_bypassing,
        {
            "apply_guardrails": "apply_guardrails",
            "route_to_agent": "route_to_agent"
        }
    )
    
    # Connect decision router to agents
    workflow.add_conditional_edges(
        "route_to_agent",
        lambda x: x["next"],
        {
            "CONVERSATION_AGENT": "CONVERSATION_AGENT",
            "RAG_AGENT": "RAG_AGENT",
            "WEB_SEARCH_PROCESSOR_AGENT": "WEB_SEARCH_PROCESSOR_AGENT",
            "BRAIN_TUMOR_AGENT": "BRAIN_TUMOR_AGENT",
            "CHEST_XRAY_AGENT": "CHEST_XRAY_AGENT",
            "SKIN_LESION_AGENT": "SKIN_LESION_AGENT",
            "needs_validation": "RAG_AGENT"  # Default to RAG if confidence is low
        }
    )
    
    # Connect agent outputs to validation check
    workflow.add_edge("CONVERSATION_AGENT", "check_validation")
    # workflow.add_edge("RAG_AGENT", "check_validation")
    workflow.add_edge("WEB_SEARCH_PROCESSOR_AGENT", "check_validation")
    workflow.add_conditional_edges("RAG_AGENT", confidence_based_routing)
    workflow.add_edge("BRAIN_TUMOR_AGENT", "check_validation")
    workflow.add_edge("CHEST_XRAY_AGENT", "check_validation")
    workflow.add_edge("SKIN_LESION_AGENT", "check_validation")

    workflow.add_edge("human_validation", "apply_guardrails")
    workflow.add_edge("apply_guardrails", END)
    
    workflow.add_conditional_edges(
        "check_validation",
        lambda x: x["next"],
        {
            "human_validation": "human_validation",
            END: "apply_guardrails"  # Route to guardrails instead of END
        }
    )
    
    # workflow.add_edge("human_validation", END)
    
    # Compile the graph
    return workflow.compile(checkpointer=memory)


def init_agent_state() -> AgentState:
    """Initialize the agent state with default values."""
    return {
        "messages": [],
        "agent_name": None,
        "current_input": None,
        "has_image": False,
        "image_type": None,
        "output": None,
        "needs_human_validation": False,
        "retrieval_confidence": 0.0,
        "current_rag_confidence_threshold": config.rag.min_retrieval_confidence,
        "bypass_routing": False,
        "insufficient_info": False,
        "chart_path": None
    }


def process_query(query: Union[str, Dict], conversation_history: List[BaseMessage] = None) -> str:
    """
    Process a user query through the agent decision system.
    
    Args:
        query: User input (text string or dict with text and image)
        conversation_history: Optional list of previous messages, NOT NEEDED ANYMORE since the state saves the conversation history now
        
    Returns:
        Response from the appropriate agent
    """
    # Initialize the graph
    graph = create_agent_graph()

    # # Save Graph Flowchart
    # image_bytes = graph.get_graph().draw_mermaid_png()
    # decoded = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), -1)
    # cv2.imwrite("./assets/graph.png", decoded)
    # print("Graph flowchart saved in assets.")
    
    # Initialize state
    state = init_agent_state()
    # if conversation_history:
    #     state["messages"] = conversation_history
    
    # Add the current query
    state["current_input"] = query

    # To handle image upload case
    if isinstance(query, dict):
        query = query.get("text", "") + ", user uploaded an image for diagnosis."
    
    state["messages"] = [HumanMessage(content=query)]

    # Emit USER_INPUT event (non-blocking, failures ignored)
    try:
        event = {
            "event": "USER_INPUT",
            "node": "INPUT",
            "status": "active",
            "message": "📩 Input received",
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(broadcast_event(event))
        except RuntimeError:
            def _bg():
                try:
                    asyncio.run(broadcast_event(event))
                except Exception:
                    pass
            threading.Thread(target=_bg, daemon=True).start()
    except Exception:
        pass

    # result = graph.invoke(state, thread_config)
    result = graph.invoke(state, thread_config)
    # print("######### DEBUG 4:", result)
    # state["messages"] = [result["messages"][-1].content]

    # Keep history to reasonable size (ANOTHER OPTION: summarize and store before truncating history)
    if len(result["messages"]) > config.max_conversation_history:  # Keep last config.max_conversation_history messages
        result["messages"] = result["messages"][-config.max_conversation_history:]

    # visualize conversation history in console
    for m in result["messages"]:
        m.pretty_print()
    
    # Add the response to conversation history
    # Emit RESPONSE event (non-blocking)
    try:
        ev = {
            "event": "RESPONSE",
            "node": "OUTPUT",
            "status": "success",
            "message": "📤 Sending response",
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(broadcast_event(ev))
        except RuntimeError:
            def _bgr():
                try:
                    asyncio.run(broadcast_event(ev))
                except Exception:
                    pass
            threading.Thread(target=_bgr, daemon=True).start()
    except Exception:
        pass
    return result