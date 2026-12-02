import pandas as pd
import numpy as np
import bcrypt
import json

from datetime import datetime
from redis import Redis
from redis.commands.search.query import Query
from redis.commands.search.index_definition import (
    IndexDefinition,
    IndexType
)
from redis.commands.search.field import (
    TextField,
    VectorField
)

from typing import List
from data_model import User, UserBaseData


REDIS_HOST      = "localhost"
REDIS_PORT      = 6379
REDIS_PASSWORD  = ""
VECTOR_DIM      = 1536 #768                      # initial number of vectors
PREFIX          = "doc"                     # prefix for the document keys
DISTANCE_METRIC = "COSINE"                  # distance metric for the vectors (ex. COSINE, IP, L2)

class RedisUserCode:
    CREATE_USER_SUCCESS = 0
    USER_EXIST = 1
    USER_NOT_EXIST = 2
    USER_EMAIL_EXIST = 3
    USER_EMAIL_NOT_EXIST = 4

class RedisClass(Redis):
    def __init__(self, 
            redis_host: str = REDIS_HOST,
            redis_port: int = REDIS_PORT,
            redis_password: str = REDIS_PASSWORD
        ):
        self.redis_host         = redis_host
        self.redis_port         = redis_port
        self.redis_password     = redis_password
        self.vector_numer       = 1000
        self.prefix             = PREFIX
        self.distance_metric    = DISTANCE_METRIC
        self._initialize_redis_connection()

    def _initialize_redis_connection(self) -> None:
        """ Initializes the Redis connection with the provided host, port, and password. """
        try:
            super().__init__(
                host=self.redis_host, 
                port=self.redis_port, 
                password=self.redis_password)
        except ConnectionError as e:
            # Handle the connection error
            print(f"Failed to connect to Redis: {e}")
    
    def create_index(self, 
            vector_dim:int = VECTOR_DIM, 
            index_name:str = None, 
            prefix:str = 'doc'
        ) -> None:
        """
        Creates a RediSearch index with the specified vector dimension and index name.
        Args:
            vector_dim (int): The dimension of the vectors to be indexed.
            index_name (str): The name of the index to be created.
            prefix (str): The prefix for the document keys.
        """
        text = TextField(name="text")
        text_embedding = VectorField("content_vector",
            "FLAT", {
                "TYPE": "FLOAT32",
                "DIM": vector_dim,
                "DISTANCE_METRIC": self.distance_metric,
                "INITIAL_CAP": self.vector_numer,
            }
        )
        
        fields = [text, text_embedding]

        try:
            index_info = self.ft(index_name).info()
            print(index_info)
            print("Index already exists")
        except Exception as e:
            print(e)
            # Create RediSearch Index
            self.ft(index_name).create_index(
                fields = fields,
                definition = IndexDefinition(prefix=[prefix], index_type=IndexType.HASH)
            )
            print(self.ft(index_name).info())

    def make_user_key(self, username:str) -> str:
        """ 
        Creates a key for storing user information in Redis.
        Args:
            username (str): The username of the user.
        Returns:
            str: A string representing the key for user information.
        """
        return f"username:{username}"
    
    def make_user_info_key(self, username:str) -> str:
        """ 
        Creates a key for storing user information in Redis.
        Args:
            username (str): The username of the user.
        Returns:
            str: A string representing the key for user information.
        """
        return f"username:{username}:info"

    def create_user(self, user:UserBaseData) -> dict:
        """ Creates a new user in Redis.
        Args:
            user (UserBaseData): The user object containing username, password, email, and full_name.
        Returns:
            dict: A dictionary containing user information if the user is created successfully.
        """
        user_status = self.verify_user_already_exist(user)
        if user_status != RedisUserCode.USER_NOT_EXIST: 
            return user_status
        
        username_key = self.make_user_key(user.username)

        # Create a user
        hashed_password = bcrypt.hashpw(str(user.password).encode("utf-8"), bcrypt.gensalt(10))
        next_id = self.incr("total_users")
        user_key = f"user:{next_id}"
        self.set(username_key, user_key)
        self.hmset(user_key, {"username": user.username, "password": hashed_password})
        
        # Add user info
        timestamp = datetime.now().isoformat()
        user_info_key = self.make_user_info_key(user.username)
        user_info = {
            "username": user.username,
            "userid": next_id,
            "email": user.email,
            "full_name": user.full_name if user.full_name else 'None',
            "current_room": 0, 
            "rooms": json.dumps([{"room_id": 0, "name": "New conversation", "create_time": timestamp, "last_time_update": timestamp}])
        }
        self.hmset(user_info_key, user_info)
        
        return user_info

    def update_room(self, username:str, user_info:dict) -> None:
        """ Updates the user's room information in Redis.
        Args:
            username (str): The username of the user.
            user_info (dict): A dictionary containing the updated user information.
        """
        new_user = dict(user_info)
        user_info_key = self.make_user_info_key(username)
        new_user["rooms"] = json.dumps(new_user["rooms"])
        self.hmset(user_info_key, new_user)

    def get_user(self, username:str) -> dict:
        """ Retrieves user information by username.
        Args:
            username (str): The username of the user.
        Returns:
            dict: A dictionary containing user information, or None if the user does not exist.
        """
        user_info_key = self.make_user_info_key(username)
        
        user_info = self.hgetall(user_info_key)
        if isinstance(user_info, dict) and not user_info:
            return None

        user_info = {key.decode(): value.decode() if isinstance(value, bytes) else value for key, value in user_info.items()}
        user_info["rooms"] = json.loads(user_info["rooms"])
        
        return user_info

    def get_all_user_info(self) -> List[dict]:
        """ Retrieves all user information from Redis.
        Returns:
            List[dict]: A list of dictionaries containing user information.
        """
        all_user_info = []
        # Fetch all keys matching the pattern "username:*:info"
        keys = self.keys("username:*:info")
        for key in keys:
            user_info = self.hgetall(key)
            all_user_info.append(user_info)
        return all_user_info
    
    def get_user_room_list(self, username:str) -> List[dict]:
        """ Retrieves the list of rooms for a given username.
        Args:
            username (str): The username of the user.
        Returns:
            List[dict]: A list of rooms associated with the user, or None if the user does not exist.
        """
        user_info_key = self.make_user_info_key(username)
        info_list = ["rooms"]
        user_info = self.hmget(user_info_key, info_list)
        if user_info == None:
            return None
        
        return json.loads(user_info[0])

    def get_password_hash(self, username:str) -> str:
        """ Retrieves the password hash for a given username.
        Args:
            username (str): The username of the user.
        Returns:
            str: The password hash if the user exists, None otherwise.
        """
        username_key = self.make_user_key(username)
        user_key = self.get(username_key)
        if user_key == None:
            return None
        
        u_p = self.hmget(user_key, "password")
        if u_p[0] == None:
            return None

        result = list(map(lambda x: x.decode("utf-8"), u_p))
        return result[0]

    def verify_user_already_exist(self, user: UserBaseData) -> int:
        """ Verifies if a user already exists in Redis.
        Args:
            user (UserBaseData): The user object containing username and email.
        Returns:
            int: Returns a code indicating the status of the user:
                - RedisUserCode.USER_EXIST: User already exists.
                - RedisUserCode.USER_EMAIL_EXIST: Email already exists.
                - RedisUserCode.USER_NOT_EXIST: User does not exist.
        """
        username_key = self.make_user_key(user.username)
        user_key = self.get(username_key)
        if user_key != None:
            return RedisUserCode.USER_EXIST
        
        all_user_info = self.get_all_user_info()
        for user_info in all_user_info:
            print("start")
            print(user_info)
            if user_info[b'email'] == user.email.encode('utf-8'):
                return RedisUserCode.USER_EMAIL_EXIST
        
        return RedisUserCode.USER_NOT_EXIST        

    def delete_user(self, username: str) -> None:
        """ Deletes a user from Redis by their username.
        Args:
            username (str): The username of the user to delete.
        """
        username_key = self.make_user_key(username)
        user_key = self.get(username_key)
        u_p = self.hmget(user_key, "username")
        self.delete(user_key)
        self.delete(username_key)

    def init_redis(self) -> None:
        # We store a counter for the total users and increment it on each register
        total_users_exist = self.exists("total_users")
        if not total_users_exist:
            # This counter is used for the id
            self.set("total_users", 0)
            # Some rooms have pre-defined names. When the clients attempts to fetch a room, an additional lookup
            # is handled to resolve the name.
            # Rooms with private messages don't have a name
            # self.set(f"room:0:name", "General")

    def search_redis(self,
        embedded_query: list,
        index_name: str,
        vector_field: str = "content_vector",
        return_fields: list = ["text", "vector_score"],
        hybrid_fields: str = "*",
        k: int = 20,
        print_results: bool = False,
        get_doc_id: bool = False
    ) -> List[dict]:
        # Prepare the Query
        base_query = f'{hybrid_fields}=>[KNN {k} @{vector_field} $vector AS vector_score]'
        query = (
            Query(base_query)
            .return_fields(*return_fields)
            .sort_by("vector_score")
            .paging(0, k)
            .dialect(2)
        )
        params_dict = {"vector": np.array(embedded_query).astype(dtype=np.float32).tobytes()}

        # perform vector search
        results = self.ft(index_name).search(query, params_dict)

        data = []
        data_score = []
        data_doc_id  = []
        for i, article in enumerate(results.docs):
            score = 1 - float(article.vector_score)
            if print_results:
                print(f"{i}. {article.text} (Score: {round(score ,3) })")
            data_score.append(score)
            data.append(article.text)
            data_doc_id.append(int(article.id.split(':')[-1]))
        if get_doc_id:
            return data, data_score, data_doc_id
        else:
            return data, data_score,
        
    def searchx(self, str:str, index_name:str) -> List[str]:
        """ Searches for a string in the specified index and returns a list of documents.
        Args:
            str (str): The string to search for.
            index_name (str): The name of the index to search in.
        Returns:
            List[str]: A list of documents that match the search string.
        """
        query = (
            Query(str)
            .paging(0, 2000)
        )        
        try: 
            results = self.ft(index_name).search(query)
        except Exception as e:
            print(e)
            return []
        data = []
        for i, article in enumerate(results.docs):
            #print(f"i: {i}, {article.text}")
            #print("-------------------------------")
            data.append(article.text)
        return data

    def index_documents(self, index: str, documents: pd.DataFrame, prefix: str=None) -> None:
        """
        Indexes documents into Redis using a pipeline.
        Args:
            index (str): The name of the index to use.
            documents (pd.DataFrame): The DataFrame containing documents to index.
            prefix (str, optional): The prefix for the document keys. Defaults to None.
        """
        prefix = prefix or self.prefix
        pipeline = self.pipeline()

        for doc in documents.to_dict("records"):
            key = f"{prefix}:{str(doc['id'])}"
            vector = np.fromstring(doc["content_vector"].strip('[]'), sep=',', dtype=np.float32)
            
            # replace list of floats with byte vectors
            doc["content_vector"] = vector.tobytes()

            pipeline.hset(key, mapping=doc)

        pipeline.execute()

    def get_index_info(self, index_name: str) -> bool:
        """ 
        Checks if the index with the given name exists.
        Args:
            index_name (str): The name of the index to check.
        Returns:
            bool: True if the index exists, False otherwise.
        """
        try:
            print(self.ft(index_name).info())
            return True
        except Exception as e:
            return False            
    
    def drop_index(self, index_name: str, delete_all_docs: bool=True) -> None:
        """ 
        Drops the index with the given name.
        Args:
            index_name (str): The name of the index to drop.
            delete_all_docs (bool): If True, deletes all documents in the index.
        """
        try:
            self.ft(index_name).info()
            self.ft(index_name).dropindex(delete_all_docs)
        except Exception as e:
            print(e)
            print(f"Index {index_name} is not exists!")