from pydantic import BaseModel

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: str | None = None

class User(BaseModel):
    username: str
    userid: int = None
    email: str | None = None
    full_name: str | None = None
    disabled: bool | None = None
    current_room: int = 0
    rooms: list | None = []

class UserBaseData(User):
    password: str = "" 

class UserInDB(User):
    hashed_password: str

class UserLogsReponse(BaseModel):
    logs: list[dict]

class RoomOperation(BaseModel):
    operation: str
    room_id: int
    new_name: str

class UserState:
    USER_EXIST           = 0
    USER_NOT_EXIST       = 1
    USER_EMAIL_EXIST     = 2
    USER_EMAIL_NOT_EXIST = 3

class UserRights:
    USER_INACTIVE        = 0
    USER_ACTIVE          = 1
    USER_IS_NOT_ADMIN    = 0
    USER_IS_ADMIN        = 1

class Question(BaseModel):
    message: str
    stream: bool = False