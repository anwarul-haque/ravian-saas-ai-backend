import os 
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from ai.ravian_ai import user_proxy,manager as aiManager
# from ai.ravian_ai import chat_handler
from ai.ravian_ai import queue
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            await connection.send_text(message)


connection_manager = ConnectionManager()


def root():
    return {"message": "Hello World"}


async def endpoint(websocket):
    await websocket.accept()
    while True:
        data = await websocket.receive_text()
        response =  user_proxy.initiate_chat(
            aiManager, message=data)
        # response = chat_handler(websocket, data)
        # print("information is here:",user_proxy.chat_messages[aiManager])
        await websocket.send_text(f"Message text was: {response}")
        


async def endpoint_1(websocket: WebSocket, client_id: int):
    await connection_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            # response = chat_handler(websocket, data)
            await connection_manager.send_personal_message(f"You wrote: {data}", websocket)
            await connection_manager.broadcast(f"Client #{client_id} says: {data}")
    except WebSocketDisconnect:
        connection_manager.disconnect(websocket)
        await connection_manager.broadcast(f"Client #{client_id} left the chat")