import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import openvino_genai as ov_genai
from starlette.concurrency import run_in_threadpool
from typing import List, Optional
import time
import uuid

app = FastAPI(title="OpenVINO Server")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_FOLDER = r"C:\Users\nuthalapati.karthik\Dev\tools\OpenVino\models"

state = {
    "pipe": None,
    "current_model": None,
    "system_prompt": "",
    "is_loaded": False
}

# Pydantic models
class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: float = 0.0
    max_tokens: Optional[int] = 512

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[dict]
    usage: dict

def get_models():
    if not os.path.exists(MODELS_FOLDER):
        return []
    
    models = []
    for item in os.listdir(MODELS_FOLDER):
        item_path = os.path.join(MODELS_FOLDER, item)
        if os.path.isdir(item_path):
            models.append(item)
    return models

def load_model_with_system_prompt(model_name: str, system_prompt: str = ""):

    if state["pipe"] is None or state["current_model"] != model_name:
        model_path = os.path.join(MODELS_FOLDER, model_name)
        
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
        
        print(f"Loading model: {model_name}")
        
        try:
            # Load pipeline
            pipe = ov_genai.LLMPipeline(model_path, "CPU")
            pipe.start_chat()
            
            # Bake system prompt if provided
            if system_prompt:
                pipe.generate(f"System: {system_prompt}\n", max_new_tokens=1)
                print("System prompt baked")
            
            # Update state
            state["pipe"] = pipe
            state["current_model"] = model_name
            state["system_prompt"] = system_prompt
            state["is_loaded"] = True
            
            print(f"Model {model_name} ready")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to load: {str(e)}")
    
    return state["pipe"]

def disconnect():
    """Clear everything - called on disconnect"""
    if state["pipe"]:
        try:
            state["pipe"].finish_chat()
            print("Pipeline cleared")
        except:
            pass
    
    # Reset state
    state["pipe"] = None
    state["current_model"] = None
    state["system_prompt"] = ""
    state["is_loaded"] = False
    
    print("🔌 Server disconnected")
    return True

# ========== ONLY 3 ENDPOINTS ==========

@app.get("/v1/models")
async def list_models():
    """List available models"""
    models = get_models()
    return {
        "object": "list",
        "data": [{"id": m, "object": "model"} for m in models]
    }

@app.post("/v1/chat/completions")
async def chat_completion(request: ChatCompletionRequest):
    
    # Check if model exists
    available_models = get_models()
    if request.model not in available_models:
        raise HTTPException(status_code=404, detail=f"Model '{request.model}' not found")
    
    try:
        system_prompt = ""
        user_messages = []
        
        for msg in request.messages:
            if msg.role == "system" and not system_prompt:
                system_prompt = msg.content.strip()
            elif msg.role == "user":
                user_messages.append(msg.content.strip())
        
        if not user_messages:
            raise HTTPException(status_code=400, detail="No user message found")
        
        user_prompt = user_messages[-1]  # Last user message
        
        print(f"Request: {request.model}")
        print(f"System prompt: {'Yes' if system_prompt else 'No'}")
        print(f"User: {user_prompt[:50]}...")
        
        # Load model with system prompt (only loads once per model)
        pipe = load_model_with_system_prompt(request.model, system_prompt)
        
        # Build prompt for generation
        generation_prompt = f"User: {user_prompt}\nAssistant:"
        
        # Configure generation
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = request.max_tokens or 512
        
        # Generate response
        start_time = time.time()
        response_text = await run_in_threadpool(pipe.generate, generation_prompt, config)
        end_time = time.time()
        
        response_text = str(response_text).strip()
        
        # Clean response
        if response_text.startswith("Assistant:"):
            response_text = response_text[10:].strip()
        
        print(f"Response ({end_time-start_time:.2f}s): {response_text[:50]}...")
        
        # Return OpenAI-compatible response
        return {
            "id": f"chatcmpl-{uuid.uuid4()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": response_text
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": len(generation_prompt.split()),
                "completion_tokens": len(response_text.split()),
                "total_tokens": len(generation_prompt.split()) + len(response_text.split())
            }
        }
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/v1/disconnect")
async def api_disconnect():
    """Disconnect and clear everything"""
    disconnect()
    return {"status": "disconnected", "message": "All caches cleared"}

# ========== SERVER START ==========

if __name__ == "__main__":
    import uvicorn
    
    print(f"🚀 Starting Simple OpenVINO Server...")
    print(f"📁 Models folder: {MODELS_FOLDER}")
    
    available_models = get_models()
    if available_models:
        print(f"📦 Models: {', '.join(available_models)}")
    else:
        print("⚠️ No models found!")
    
    print(f"🌐 Server: http://0.0.0.0:1000")
    print(f"📡 Endpoints:")
    print(f"  GET  /v1/models       - List models")
    print(f"  POST /v1/chat/completions - Chat (system prompt in first message)")
    print(f"  POST /v1/disconnect   - Clear cache & disconnect")
    print(f"\n💡 System prompt loaded ONCE per model selection")
    
    uvicorn.run(app, host="0.0.0.0", port=1000)