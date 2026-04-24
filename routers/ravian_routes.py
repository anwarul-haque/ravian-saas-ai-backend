from fastapi import APIRouter, WebSocket 
from fastapi.security import HTTPBearer
import logging
from services import ravian_services

router = APIRouter(
    prefix="/v1",
    tags=["Ravian Routes"]
)

logger = logging.getLogger(__name__)
oauth2_schema = HTTPBearer()



@router.get("/")
async def root():
    return ravian_services.root()

# @router.websocket("/ws")
# async def websocket_endpoint(websocket: WebSocket):
#     return await ravian_services.endpoint(websocket)

# @router.websocket("/ws/group/{client_id}")
# async def websocket_endpoint_1(websocket: WebSocket, client_id: int):
#     return await ravian_services.endpoint_1(websocket,client_id)