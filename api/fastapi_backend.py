import os
import json
import uuid
import traceback
from config import Config
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, Union, Optional, Any
import uvicorn
from agents.agent_decision import process_query
from utils import event_bus

config = Config()

# Store the last successful response per session so validation can confirm
# the existing analysis instead of generating a fresh assistant reply.
LAST_SESSION_RESPONSE: Dict[str, Dict[str, Any]] = {}

UPLOAD_FOLDER = "uploads/backend"  # Define your desired upload folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # Create the folder if it doesn't exist

# Create output folders
SKIN_LESION_OUTPUT = "uploads/skin_lesion_output"
os.makedirs(SKIN_LESION_OUTPUT, exist_ok=True)

app = FastAPI(title="Multi-Agent Medical Chatbot", version="1.0")

# Development-friendly CORS for frontend at localhost/127.0.0.1
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the uploads directory to make images accessible via URL
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")


def store_session_response(session_id: str, result: Dict[str, Any]) -> None:
    """Persist the latest response for a session."""
    LAST_SESSION_RESPONSE[session_id] = result

class QueryRequest(BaseModel):
    query: str

# Add a health check endpoint
@app.get("/health")
def health_check():
    """Health check endpoint for Docker health checks"""
    return {"status": "healthy"}

@app.post("/chat")
def chat(request: QueryRequest, response: Response, request_obj: Request):
    """Process user text query through the multi-agent system."""

    # Generate session ID for cookie if it doesn't exist
    session_id = request_obj.cookies.get("session_id", str(uuid.uuid4()))
    
    try:
        response_data = process_query(request.query)

        response_text = response_data['messages'][-1].content
        
        # Set session cookie
        response.set_cookie(key="session_id", value=session_id)

        # Check if the agent is skin lesion segmentation and find the image path
        result = {
            "response": response_text, 
            "agent": response_data["agent_name"]
        }
        
        # If it's the skin lesion segmentation agent, check for output image
        if response_data["agent_name"] == "SKIN_LESION_AGENT, HUMAN_VALIDATION":
            segmentation_path = os.path.join(SKIN_LESION_OUTPUT, "segmentation_plot.png")
            if os.path.exists(segmentation_path):
                result["result_image"] = f"/uploads/skin_lesion_output/segmentation_plot.png"
                print(result)
            else:
                print("Skin Lesion Output path does not exist.")

        store_session_response(session_id, result)
        
        return result
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_image(response: Response, request_obj: Request, image: UploadFile = File(...), text: str = Form("")):
    """Process medical image uploads with optional text input."""

    file_path = os.path.join(UPLOAD_FOLDER, image.filename)
    with open(file_path, "wb") as file:
        file.write(await image.read())
    
    # Generate session ID for cookie if it doesn't exist
    session_id = request_obj.cookies.get("session_id", str(uuid.uuid4()))
    
    try:
        query = {"text": text, "image": file_path}
        response_data = process_query(query)
        response_text = response_data['messages'][-1].content
        chart_path = response_data.get("chart_path", None)
        chart_url = "/uploads/chest_xray_output/findings_chart.png" if chart_path else None

        # Set session cookie
        response.set_cookie(key="session_id", value=session_id)

        # Check if the agent is skin lesion segmentation and find the image path
        result = {
            "response": response_text, 
            "agent": response_data["agent_name"],
            "chart_url": chart_url,
        }
        
        # If it's the skin lesion segmentation agent, check for output image
        if response_data["agent_name"] == "SKIN_LESION_AGENT, HUMAN_VALIDATION":
            segmentation_path = os.path.join(SKIN_LESION_OUTPUT, "segmentation_plot.png")
            if os.path.exists(segmentation_path):
                result["result_image"] = f"/uploads/skin_lesion_output/segmentation_plot.png"
            else:
                print("Skin Lesion Output path does not exist.")

        store_session_response(session_id, result)
        
        # Remove temporary file after sending
        try:
            os.remove(file_path)
        except Exception as e:
            print(f"Failed to remove temporary file: {str(e)}")
        
        return result
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/validate")
def validate_medical_output(response: Response, request_obj: Request, validation_result: str = Form(...), comments: Optional[str] = Form(None)):
    """Handle human validation for medical AI outputs."""
    
    # Generate session ID for cookie if it doesn't exist
    session_id = request_obj.cookies.get("session_id", str(uuid.uuid4()))

    try:
        # Set session cookie
        response.set_cookie(key="session_id", value=session_id)

        previous_result = LAST_SESSION_RESPONSE.get(session_id, {})
        previous_response = previous_result.get("response", "")
        previous_agent = previous_result.get("agent", "")

        if validation_result.lower() == 'yes':
            return {
                "status": "validated",
                "message": "**Output confirmed by human validator:**",
                "response": previous_response or "The previous analysis has been confirmed.",
                "agent": previous_agent,
                "result_image": previous_result.get("result_image"),
                "chart_url": previous_result.get("chart_url"),
            }

        return {
            "status": "rejected",
            "comments": comments,
            "message": "**Output requires further review:**",
            "response": previous_response or "The previous analysis requires further review.",
            "agent": previous_agent,
            "result_image": previous_result.get("result_image"),
            "chart_url": previous_result.get("chart_url"),
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# WebSocket endpoint for real-time event broadcasting (non-blocking, optional)
@app.websocket("/ws/flow")
async def websocket_flow(websocket: WebSocket):
    await websocket.accept()
    await event_bus.connect(websocket)
    try:
        while True:
            # Keep the connection alive; receive but ignore incoming messages.
            # Clients can send pings or other control messages if desired.
            try:
                await websocket.receive_text()
            except WebSocketDisconnect:
                raise
            except Exception:
                # Ignore malformed messages and keep connection open
                continue
    except WebSocketDisconnect:
        await event_bus.disconnect(websocket)
    except Exception:
        # Ensure cleanup on unexpected errors
        await event_bus.disconnect(websocket)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)