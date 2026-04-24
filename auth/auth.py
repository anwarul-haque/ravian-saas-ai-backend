from fastapi import APIRouter ,Depends, HTTPException, Request

from pydantic import BaseModel
from starlette import status
from auth.models import User
from passlib.context import CryptContext
from fastapi.security import OAuth2PasswordRequestForm, OAuth2PasswordBearer
from dotenv import load_dotenv, find_dotenv

from jose import JWTError,jwt
from passlib.context import CryptContext
from datetime import datetime,timedelta
from auth.database import SessionLocal, engine
from auth import crud, models, schemas
from sqlalchemy.orm import Session
from typing import Annotated
from pydantic import BaseModel
from typing import Union




SECRET_KEY = '9f74bc93d4f3e1bb6e42a5417c3a788fd29b8f30ef95d03d4d8f78925a04cd10'
ALGORITHM = 'HS256' 

bcrypt_context = CryptContext(schemes=['bcrypt'],deprecated='auto')
oauth2_bearer = OAuth2PasswordBearer(tokenUrl='auth/token')


router = APIRouter(
    prefix= '/auth',
    tags=['auth']
)

user_router = APIRouter(
    prefix="/users",
    tags=["Users"],
    responses={404: {"description": "Not found"}},
    dependencies=[Depends(oauth2_bearer)]
)

class CreateUserRequest(BaseModel):
    username: str
    password: str
    
class Token(BaseModel):
    access_token: str
    token_type: str
    

class userOut(BaseModel):
    id: int
    name: str
    email: str
    
    class Config:
        orm_mode = True
    

class UserResponse(BaseModel):
    id: int
    name: str
    email: str
    registered_at: Union[None, datetime] = None
    
    class Config:
        orm_mode = True
        
        

def get_db():
    db = SessionLocal()
    try: 
        yield db

    finally:
        db.close()

db_dependency = Annotated[Session, Depends(get_db)]


@router.get ( "/check-user-jwt" ,status_code=status.HTTP_202_ACCEPTED)
async def check_user_jwt(token: str = Depends(oauth2_bearer),db:Session=Depends(get_db)):
    decoded_token = jwt.decode(token,SECRET_KEY,algorithms=ALGORITHM)
    merchant = decoded_token.get("merchant_id")

    if merchant == "XVCJ9432":
        db_user = crud.get_user_by_email(db, email=decoded_token.get("email"))
        if db_user:
            token = create_access_token(db_user.name,db_user.id,timedelta(minutes=60))
            return {'access_token': token, 'token_type': 'bearer'}
        
        password= bcrypt_context.hash("12wefgnmb")
        db_user = models.User(email=decoded_token.get("email"),name=decoded_token.get("name"),password=password,is_active=1)
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        token = create_access_token(db_user.name,db_user.id,timedelta(minutes=60))
        return {'access_token': token, 'token_type': 'bearer'}
    raise HTTPException(status_code=400, detail="Unknown Merchant Request")


@router.post ( "/login" )
async def login_for_access_token(form_data:OAuth2PasswordRequestForm = Depends(),db:Session=Depends(get_db)):
    
    user = authenticate_user( form_data.username, form_data.password, db)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED ,detail='unAuthorized')
    token = create_access_token(user.name,user.id,timedelta(minutes=60))
    return {'access_token': token, 'token_type': 'bearer'}


def authenticate_user(username: str, password: str,db:Session): 
    user = db.query(User).filter(User.name == username).first()
    if not user: 
        return False    
    if not bcrypt_context.verify(password, user.password) :
        return False
    return user


def create_access_token(username: str, user_id: int, expires_delta:timedelta):
    encode = {'sub': username, 'id':user_id}
    expires = datetime.now() + expires_delta
    encode.update({'exp':expires}) 
    return jwt.encode(encode, SECRET_KEY, algorithm = ALGORITHM)


@user_router.post('/me', status_code=status.HTTP_200_OK, response_model=UserResponse)
def get_user_detail(request: Request):
    return request.user


@router.get('/test', status_code=status.HTTP_200_OK)
def get_user_detail(request: Request):
    return "hello Test"


# @router.get('/users/me', response_model=userOut)
# async def get_current_user(token: str = Depends(oauth2_bearer),db:Session=Depends(get_db)):
#     user_id = validate_token_getId(token)
    
#     user = crud.get_user(db,user_id)
#     if user is None:
#         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail='user not found')
#     return user


def validate_token_getId(token:str) -> int:
    
    try:
        decoded_token = jwt.decode(token,SECRET_KEY,algorithms=ALGORITHM)
        user_id = decoded_token.get("id")
        if user_id is None:
            raise ValueError("user not found")
        return user_id
    except JWTError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail='invalid Token')
