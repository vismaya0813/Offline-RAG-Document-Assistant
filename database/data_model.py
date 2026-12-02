from pydantic import BaseModel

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
