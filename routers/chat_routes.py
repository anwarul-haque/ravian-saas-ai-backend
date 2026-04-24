from fastapi import FastAPI, WebSocket, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse
import uuid
from ai.autogen_group_chat import AutogenChat
from ai.sherlock_ai import SherlockAI
from ai.ravian_ai import DataAgent
import asyncio
from ast import literal_eval
import uvicorn
from dotenv import load_dotenv, find_dotenv
import json
import os
from fastapi import APIRouter, WebSocket 
from fastapi.security import HTTPBearer
import logging
from services import ravian_services
# from auth.auth import user_router

router = APIRouter(
    prefix="/v1",
    tags=["Chat Routes"]
)

logger = logging.getLogger(__name__)
oauth2_schema = HTTPBearer()


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[AutogenChat] = []

    async def connect(self, autogen_chat: AutogenChat):
        await autogen_chat.websocket.accept()
        self.active_connections.append(autogen_chat)

    async def disconnect(self, autogen_chat: AutogenChat):
        autogen_chat.client_receive_queue.put_nowait("DO_FINISH")
        print(f"autogen_chat {autogen_chat.chat_id} disconnected")
        self.active_connections.remove(autogen_chat)


manager = ConnectionManager()


async def send_to_client(autogen_chat: AutogenChat):
    while True:
        reply = await autogen_chat.client_receive_queue.get()
        if reply and reply == "DO_FINISH":
            autogen_chat.client_receive_queue.task_done()
            break
        await autogen_chat.websocket.send_text(json.dumps(reply))

        autogen_chat.client_receive_queue.task_done()
        await asyncio.sleep(0.05)
    
async def receive_from_client(autogen_chat: AutogenChat):
    while True:
        data = await autogen_chat.websocket.receive_text()
        if data and data == "DO_FINISH":
            await autogen_chat.client_receive_queue.put("DO_FINISH")
            await autogen_chat.client_sent_queue.put("DO_FINISH")
            break
        
        await autogen_chat.client_sent_queue.put(data)
        await asyncio.sleep(0.05)

@router.websocket("/ws/{chat_id}")
async def websocket_endpoint(websocket: WebSocket, chat_id: str):
    try:
        autogen_chat = AutogenChat(chat_id=chat_id, websocket=websocket)
        await manager.connect(autogen_chat)
        data = await autogen_chat.websocket.receive_text()
        future_calls = asyncio.gather(send_to_client(autogen_chat), receive_from_client(autogen_chat))
        
        await autogen_chat.start(data)
        print("DO_FINISHED")
    except Exception as e:
        print("ERROR", str(e))
    finally:
        try:
            # os.remove("A:/Ravian/ravian_V1/ravian-mvp-backend/coding")
            # os.remove(f"A:/Ravian/ravian_V1/ravian-mvp-backend/UploadFiles/{chat_id}")
            await manager.disconnect(autogen_chat)
        except:
            pass


# @user_router.post('/upload-file')
# async def upload_csv_file(file: UploadFile=File(...)):
    
#     chat_id = str(uuid.uuid4())
#     folder_path = f"./UploadFiles/{chat_id}"
#     if not os.path.exists(folder_path):
#         os.makedirs(folder_path)

#     # Construct the file path
#     file_path = os.path.join(folder_path, file.filename)

#     # Write the file to the folder
#     with open(file_path, "wb") as f:
#         content = await file.read()
#         f.write(content)

#     abspath = os.path.abspath(file_path).replace("\\", "/")
#     return {"file_path": f"xx_xx {abspath}", "chat_id": chat_id}


@router.post('/sherlock')
async def start_sherlock(url: str, question: str):
    sherlockAI = SherlockAI(url, question)
    finalResult = sherlockAI.start()
    return {"finalResult": finalResult}
