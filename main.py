from fastapi import FastAPI, WebSocket, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware import Middleware
from starlette.middleware.sessions import SessionMiddleware  # Import SessionMiddleware
from routers import ravian_routes, chat_routes
import openai
import os
from dotenv import load_dotenv, find_dotenv

from jose import JWTError, jwt
from passlib.context import CryptContext
from datetime import datetime, timedelta
# from auth.database import SessionLocal, engine
# from auth import auth, crud, models, schemas
# from sqlalchemy.orm import Session
# import auth.auth
from starlette.middleware.authentication import AuthenticationMiddleware
# from auth.security import JWTAuth
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ai.sherlock_ai import SherlockAI
from pydantic import BaseModel


# Load environment variables from .env file
_ = load_dotenv(find_dotenv()) 

# Setup OpenAI API key
openai.api_key = os.environ['OPENAI_API_KEY']

# Initialize the FastAPI application with middleware
middleware = [
    Middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=True, allow_methods=['*'], allow_headers=['*']),
]

origins = [
    "https://localhost:3000",
    "http://localhost",
    "http://localhost:8080",
]

app = FastAPI(middleware=middleware)
# app.add_middleware(AuthenticationMiddleware, backend=JWTAuth())
app = FastAPI(debug=False)

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Add session middleware
# app.add_middleware(SessionMiddleware, secret_key=os.getenv("SECRET_KEY"))

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_main():
    return {"msg": "Hello From Ravian Ai","status":"Online"}


class SherlockInput(BaseModel):
    fileLocation: str
    question: str

@app.post('/sherlock')
async def start_sherlock(userInput:SherlockInput):
    sherlockAI = SherlockAI(userInput.fileLocation, userInput.question)
    finalResult = sherlockAI.start()
    return {"finalResult": finalResult}

# Database setup
# models.Base.metadata.create_all(bind=engine)

# def get_db():
#     db = SessionLocal()
#     try:
#         yield db
#     finally:
#         db.close()

app.autogen_chat = {}

# Include other routers as needed
app.include_router(chat_routes.router)
# Include the authentication router
# app.include_router(auth.auth.router)
# app.include_router(auth.auth.user_router)