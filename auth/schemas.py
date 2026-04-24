from pydantic import BaseModel


class UserBase(BaseModel):
    email: str
    name: str
    password: str


class UserCreate(UserBase):
    pass 


class User(UserBase):
    id : int
    is_active : bool

    class Config:
        orm_model = True
