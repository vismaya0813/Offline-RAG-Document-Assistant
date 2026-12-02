import os
import sys
import openai
import json
import logging

from typing import List
from datetime import datetime, timedelta, timezone
#from dotenv import load_dotenv
from typing import Annotated
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from passlib.context import CryptContext
from pydantic import BaseModel
#from pydantic_settings import SettingsConfigDict, BaseSettings
from pydantic import ValidationError
from jose import JWTError, jwt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from rag_bot import Settings, RAGBot
from data_model import Token, TokenData, User, UserBaseData, RoomOperation, UserState, UserRights, Question
from typing import List,Optional

############# Start Init for corebot ################
settings        = Settings()
rag_bot         = RAGBot(settings)
openai.api_key  = settings.openai_api_key
############# End Init for corebot ##################

pwd_context     = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme   = OAuth2PasswordBearer(tokenUrl="token")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def verify_password(plain_password:str, hashed_password:str) -> bool:
    """Verify a plain password against a hashed password."""
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password:str) -> str:
    """Hash a plain password."""
    return pwd_context.hash(password)

def get_user(username: str) -> User | None:
    """Retrieve user information by username."""
    user_info = rag_bot.get_user_info(username)
    return User(**user_info) if user_info else user_info

def authenticate_user(username: str, password: str) -> User | None:
    """Authenticate a user by username and password."""
    hashed_password = rag_bot.get_user_hash_password(username)
    
    if not verify_password(password, hashed_password):
        return False

    return get_user(username)

def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    """Create a JWT access token."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
    
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return encoded_jwt

def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> User:
    """Get the current user from the JWT token."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username)
    except JWTError:
        raise credentials_exception
    user = get_user(username=token_data.username)
    if user is None:
        raise credentials_exception
    return user

async def get_current_active_user(
    current_user: Annotated[User, Depends(get_current_user)]
) -> User:
    """Get the current active user."""
    print(current_user.model_dump)
    #if current_user.active == UserRights.USER_INACTIVE:
    #    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Inactive user")
    return current_user

@app.post("/token")
async def login_for_access_token(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()]
) -> Token:
    """Login and return an access token."""
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    """
    if user.active == UserRights.USER_INACTIVE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User is not activated",
        )
    """
    access_token_expries = timedelta(minutes=settings.jwt_access_token_expire_minutes)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expries
    )
    
    rag_bot.create_new_room(User(**{"username": form_data.username}))
    return Token(access_token=access_token, token_type="bearer")

@app.post("/users/create")
async def register_new_user(
    user: UserBaseData
):
    """Register a new user."""
    result = rag_bot.create_new_user(user)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create new user"
        )
    elif result == UserState.USER_EXIST:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User already exists"
        )
    elif result == UserState.USER_EMAIL_EXIST:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already exists"
        )
    else:
        return result


@app.get("/users/me", response_model=User)
async def read_users_me(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> User:
    """Get the current active user's information."""
    return current_user

@app.get("/users/me/history")
async def read_users_me_history(
    room_id: int, limit: int,
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> List[dict]:
    """Get the chat history of the current user in a specific room."""
    logs = rag_bot.get_user_logs(current_user.userid, room_id, limit)
    return logs

@app.get("/users/register/list")
async def get_list_user_register(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> List[User]:
    """Get a list of users who are registered but not yet activated."""
    if current_user.administrator != UserRights.USER_IS_ADMIN:
        raise HTTPException(status_code=403, detail="You do not have permission to access this resource.")
    
    return rag_bot.get_user_info_base_status(UserRights.USER_INACTIVE)

@app.put("/users/active")
async def activate_user(
    users: List[User],
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> None:
    """Activate a list of users."""
    if current_user.administrator != UserRights.USER_IS_ADMIN:
        raise HTTPException(status_code=403, detail="You do not have permission to access this resource.")
    rag_bot.logger.log(logging.INFO, f"{users}")
    rag_bot.active_users(users)
    return None


@app.post("/users/me/new_room")
async def create_new_room(
    current_user: Annotated[User, Depends(get_current_active_user)]
):
    try:
        result = rag_bot.create_new_room(current_user)
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Not able to create new room."
            )

        return User(**result)
    except ValidationError as ve:
        # Handle Pydantic validation errors
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Validation error: {ve}"
        )
    except Exception as e:
        # Handle other unexpected errors
        print(f"An error occurred in create_new_room: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error."
        )

@app.put("/users/me/update_room")
async def update_user_room_info(
    room_operation: RoomOperation,
    current_user: Annotated[User, Depends(get_current_active_user)]
):
    result = rag_bot.update_user_room(current_user, room_operation)
    
    if result == None:
        raise HTTPException(status_code=400, detail="Invalid operation")

    return result

class Message(BaseModel):
    message: str
    sendTime: Optional[str] = None  
    sender: str
    rerank_option: Optional[str] = None  
    embedding_option: Optional[str] = None  
    room_id: Optional[int] = None  

    """
    def get_new_question(self):
        return self.messages.get('message', None)
    
    def get_rerank_option(self):
        return self.messages.get('rerank_option', None)
    
    def get_embedding_option(self):
        return self.messages.get('embedding_option', None)

    def get_room_id(self):
        return self.messages.get('room_id', 0)
    """
@app.post("/chat")
async def chat_handler(
    n_message: List[dict],
    user: Annotated[User, Depends(get_current_active_user)]
):
    message = []
    for msg in n_message:
        new_message = Message(**msg)  # Convert the dictionary to a Message object
        message.append(new_message)

    latest_message = message[-1]
    #question = message.get_new_question()
    #rerank_option = message.get_rerank_option()
    #embedding_option = message.get_embedding_option()
    #room_id = message.get_room_id()
    rerank_option = latest_message.rerank_option
    embedding_option = latest_message.embedding_option
    room_id = latest_message.room_id

    async def generate_response():
        try:
            async for point in rag_bot.askBot(user.userid,
                    room_id,
                    message,
                    rerank_option=rerank_option, 
                    embedding_option=embedding_option):
                if point is not None:
                    stream_answer = point.encode("utf-8")
                    yield stream_answer
        except StopAsyncIteration:
            raise StopIteration

    return StreamingResponse(generate_response(), media_type='text/event-stream')

@app.post("/test_chat")
async def test_chat(req: Question):
    async def generate_response():
        async for point in rag_bot.test_bot(req.message):
            if point:
                yield point.encode("utf-8")

    if req.stream:
        return StreamingResponse(generate_response(), media_type='text/event-stream')
    
    answers = ""
    async for point in rag_bot.test_bot(req.message):
        if point:
            answers += point
    return answers


@app.get("/chat/supported_topic")
async def get_supported_topic(
    user: Annotated[User, Depends(get_current_active_user)]
):
    with open('data/document_supported.txt', 'r') as file:
        parsed_data = json.load(file)
    return parsed_data

