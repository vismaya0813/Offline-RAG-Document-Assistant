import os
import re
import sys
#import time
#import json
#import openai
#import argparse
import logging
import reranker
import tiktoken
import pandas as pd

from os import getenv
from pydantic_settings import SettingsConfigDict, BaseSettings
#from transformers import AutoModel,AutoTokenizer
#from datetime import datetime
from typing import AsyncGenerator,List

#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core_bot import CoreBot, EmbeddingConfig
from redis_db import RedisClass
from data_model import User, RoomOperation
from user_manager import UserManager
from prompt import PromptTemplate

# Default setting
RAG_CHATBOT_LOG         = 'logs/cost_QA.txt'
CROSS_ENCODER_DEF_MODEL = []
DATABASE_HOST_DEFAULT   = '127.0.0.1'
DATABASE_PORT_DEFAULT   = 6379
CHAT_HISTORY_FILE       = "logs/chat_history.txt"
DEFAULT_TOKENIZER_MODEL = "gpt-3.5-turbo-1106"

class Settings(BaseSettings):
    openai_api_key: str         = ''
    gen_ai_base_url: str        = None
    embedding_base_url: str     = None
    database_host: str          = DATABASE_HOST_DEFAULT
    database_port: int          = DATABASE_PORT_DEFAULT
    gen_ai_model: str           = 'gpt-3.5-turbo'
    embedding_model: str        = 'jina-embeddings-v2-base-en'
    cross_encoder_model: str    = ''
    cert_path: str      = ''
    jwt_secret_key: str = ''
    jwt_algorithm: str  = ''
    jwt_access_token_expire_minutes: int = 30
    allowed_origins: List[str]  = ['http://localhost', 'http://localhost:3000']

    model_config = SettingsConfigDict(env_file=getenv("ENV_FILE", ".env"))

class RAGBot(CoreBot):
    def __init__(self, settings: Settings):
        super().init_logger(RAG_CHATBOT_LOG)
        self.logger.log(
            logging.INFO, f"Redisdb- Initiating a connection to the database\n"
        )

        self.redis_db = RedisClass(
            redis_host=settings.database_host,
            redis_port=settings.database_port
        )

        self.user_manager = UserManager(self.redis_db)
        self.logger.log(logging.INFO, f"Corebot- Initiating corebot\n")

        super().__init__(
            settings.openai_api_key.strip(), 
            settings.gen_ai_base_url.strip(),
            settings.embedding_base_url.strip(),
            self.redis_db
        )
        
        # Init LLM Model
        self.init_llm_model(settings)
        self.models = self.init_cross_encoder_model_name('model')
        self.cross_encode = reranker.init_model(self.cross_encoder_model_path)
        self.init_tokenizer()
        
    def init_llm_model(self, settings: Settings) -> None:
        """ Initializes the LLM, embedding, and cross-encoder models based on the provided settings."""
        # Init LLM Model
        llm_config = self.base_config.get("llm", None)
        if llm_config is None:
            raise ValueError("LLM configuration is missing in base_config.")
        else:
            llm_model = llm_config.get(settings.gen_ai_model, None)
            if llm_model is None:
                raise ValueError(f"LLM model '{settings.gen_ai_model}' not found in LLM configuration.")
            
            self.base_model = llm_model.get("base_model", None)
            self.llm_model_name = llm_model.get("model_name", None)
            self.llm_max_length = llm_model.get("max_length", None)
            self.llm_temperature = llm_model.get("temperature", None)
            self.llm_top_p = llm_model.get("top_p", None)
            self.llm_batch_size = llm_model.get("batch_size", None)
        
        if not all([self.llm_model_name, self.llm_max_length, self.llm_temperature, self.llm_top_p, self.llm_batch_size]):
            raise ValueError("Incomplete LLM model configuration.")
        
        # Init Embedding Model
        embedding_config = self.base_config.get("embedding", None)
        if embedding_config is None:
            raise ValueError("Embedding configuration is missing in base_config.")
        else:
            embedding_model = embedding_config.get(settings.embedding_model, None)
            if embedding_model is None:
                raise ValueError(f"Embedding model '{settings.embedding_model}' not found in embedding configuration.")
            self.embedding_model_name = embedding_model.get("model_name", None)
            self.embedding_model_index = embedding_model.get("index_name", None)
            self.embedding_vector_dim = embedding_model.get("vector_dim", None)
            self.embedding_prefix = embedding_model.get("prefix", None)
        
        if not all([self.embedding_model_name, self.embedding_model_index, self.embedding_vector_dim, self.embedding_prefix]):
            raise ValueError("Incomplete embedding model configuration.")        
        
        # Init Cross Encoder Model
        cross_encoder_config = self.base_config.get("cross_encoder", None)
        if cross_encoder_config is None:
            self.logger.log(
                logging.WARNING, "Cross encoder configuration is missing in base_config."
            )
        else:
            cross_encoder_model = cross_encoder_config.get(settings.cross_encoder_model, None)
            if cross_encoder_model is None:
                self.logger.log(
                    logging.WARNING, f"Cross encoder model '{settings.cross_encoder_model}' not found in cross encoder configuration."
                )
            else:
                self.cross_encoder_model_name = cross_encoder_model.get("model_name", None)
                self.cross_encoder_model_path = cross_encoder_model.get("model_path", None)
                self.cross_encoder_max_length = cross_encoder_model.get("max_length", None)

        if not all([self.cross_encoder_model_name, self.cross_encoder_model_path, self.cross_encoder_max_length]):
            self.logger.log(
                logging.WARNING, "Incomplete cross encoder model configuration."
            )

        # Init Domain Key Words
        keywords_config = self.base_config.get("domain_keywords", None)
        if keywords_config is None:
            self.logger.log(
                logging.WARNING, "Domain keywords configuration is missing in base_config."
            )
        else:
            keywords_domain = keywords_config.get("networking", None)
            self.keywords_file = keywords_domain.get("keywords_path", None) if keywords_domain else None

    def get_embedding_index(self, embedding_type: str) -> str:
        """Returns the embedding index based on the embedding type."""
        if embedding_type not in vars(EmbeddingConfig).values():
            raise ValueError(f"Invalid embedding type: {embedding_type}")
        return self.embedding_model_index
    
    def get_vector_dim(self, embedding_type: str) -> int:
        """Returns the vector dimension for the specified embedding type."""
        if embedding_type not in vars(EmbeddingConfig).values():
            raise ValueError(f"Invalid embedding type: {embedding_type}")
        return self.embedding_vector_dim

    def get_prefix(self, embedding_type: str) -> str:
        """Returns the prefix for the specified embedding type."""
        if embedding_type not in vars(EmbeddingConfig).values():
            raise ValueError(f"Invalid embedding type: {embedding_type}")
        return self.embedding_prefix

    def init_cross_encoder_model_name(self, model_path: str) -> List[str]:
        """Initializes the cross-encoder model names from the specified model path."""
        sub_dir = [f"{model_path}/{model_name}" for model_name in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, model_name)) and 'model' in model_name]

        return sub_dir

    def create_new_user(self, user:User) -> dict:
        """ Creates a new user in the system."""
        return self.user_manager.create_user(user)

    def create_new_room(self, user:User) -> dict:
        """ Creates a new room for the user."""
        return self.user_manager.create_room(user)
    
    def update_user_room(self, user:User, room_operation: RoomOperation) -> any:
        return self.user_manager.update_user_room(user, room_operation)
    
    def active_users(self, user_list: List[User]) -> None:
        """Activates a list of users by setting their status to active."""
        for user in user_list:
            self.user_manager.set_activate_user(user.username)

    def get_user_info(self, username: str) -> User | None:
        """Returns user information based on the username."""
        return self.user_manager.get_user(username)

    def get_user_info_base_status(self, status) -> List[User]:
        """Returns a list of user information based on their status."""
        return self.user_manager.get_user_by_status(status)

    def get_user_hash_password(self, username: str) -> str | None:
        """Returns the hashed password for the specified username."""
        return self.user_manager.get_user_hash_password(username)

    def get_user_logs(self, user_id:str, room_id: int, num_logs:int = -1) -> List[dict]:
        """Returns a list of user logs for the specified user ID and room ID."""
        return self.user_manager.get_user_logs(user_id, room_id, num_logs)

    def get_key_words_list(self) -> dict:
        """Returns a dictionary of key words and their meanings from the keywords file."""
        dict = {}
        if self.keywords_file and not os.path.exists(self.keywords_file):
            return dict

        with open(self.keywords_file, "r") as file:
            for line in file:
                words = line.strip().split()
                
                if not words:
                    continue
            
                key = words[0]
                dict[key] = line.strip().split(maxsplit=1)[-1]
        return dict

    def add_key_words_mean_in_query(self, query: str, key_words: dict) -> str:
        """Adds key words and their meanings to the query if they are present in the query."""
        added_words = set()
        query_words = re.split(r'\s+|/|-', query)
        query_words = [word for word in query_words if word]
        
        for word in query_words:
            if word in key_words and word not in added_words:
                query += f'\n{word} - {key_words[word]}'
                added_words.add(word)

        return query

    def init_tokenizer(self):
        """Initializes the tokenizer for the given model."""
        # try:
        #     self.tokenizer = AutoTokenizer.from_pretrained("./tokenizer", trust_remote_code=True, local_files_only=True)
        # except Exception as e:
        #     raise ValueError(f"Could not initialize tokenizer for model. Please check the model name or path.")
        pass
    
    def get_num_tokens(self, text: str, model: str=DEFAULT_TOKENIZER_MODEL) -> int:
        """
            Return the number of tokens in a string.
            This is a placeholder implementation.
            Need to correct the implementation to use the tokenizer.
        """
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))

    def strings_ranked_by_relatedness(
        self,   
        query: str,
        top_n: int = 20
    ) -> tuple[list[str], list[float]]:
        """Returns a list of strings and relatednesses, sorted from most related to least."""        
        key_words = self.get_key_words_list()
        query = self.add_key_words_mean_in_query(query, key_words)

        query_embedding_response = self.embedding_client.embeddings.create(
                                        model=self.embedding_model_name,
                                        input=query)
        
        query_embedding = query_embedding_response.data[0].embedding
        
        self.logger.info("Start search the information in database.")
        
        index_name = self.get_embedding_index(self.embedding_model_index)
        text, score = self.database.search_redis(query_embedding, index_name=index_name, k=top_n, print_results=False)
                
        return text, score

    def format_rag_message(
        self,
        query: str,
        token_budget: int = 8192 - 3000,
    ) -> list[dict]:
        """Formats the RAG message with the query and related documents."""
        strings, relatednesses = self.strings_ranked_by_relatedness(query)
        
        if self.cross_encode and 'swlogd' not in query:
            self.logger.info('Start rerank the data')
            t, docs_bf_rerank, docs_af_rerank, score_af_rerank = reranker.start_predict(
                query, strings, self.cross_encode
            )
        else:
            t = docs_bf_rerank = strings
            docs_af_rerank = ''
            score_af_rerank = ''

        self.logger.info(
            'Synthesize all information for the question before sending it to openai for processing.'
        )
        
        question = f"\n\nQuestion: {query}"
        message = PromptTemplate.prompt_user_chat()
        
        #actual_top = 10
        #t = t[:actual_top]
        for string in t:
            next_article = f'\n"""\n{string}\n"""'
            if (
                self.get_num_tokens(message + next_article + question)
                > token_budget
            ):
                break
            else:
                message += next_article
        
        self.logger.debug(f"numtoken {self.get_num_tokens(message)} len {len(message)}")
        summary_message = message + question
        self.logger.info(summary_message)

        messages = [
            {"role": "system", "content": PromptTemplate.prompt_system_chat()},
            {"role": "user", "content": summary_message}
        ]

        if not os.path.exists(CHAT_HISTORY_FILE):
            os.makedirs(os.path.dirname(CHAT_HISTORY_FILE), exist_ok=True)
        
        with open(CHAT_HISTORY_FILE, "w") as file:
            file.write(query)
            file.write("\n")
            file.write(message)
    
        self.logger.info(f"User actually question is: {query}")
        self.logger.info(f"Sending data to LLM server...\n")

        return messages

    async def ask(
        self,
        model: object, 
        messages: dict[str],
        temperature: float = 0.2,
        stream: bool = True
    ) -> AsyncGenerator[str, None]:
        """Asks the bot a question and returns the answer."""
        response = await self.llm_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            stream=stream
        )
        
        text_response = ""
        text_response_full = ""

        async for point in response:
            text_response = point.choices[0].delta.content
            text_response_full += text_response if text_response is not None else ''
            yield text_response
        
    async def askBot(
        self,
        user_id: str,
        room_id: int,
        input_text: List[dict],
        rerank_option: str | None = 'None', 
        embedding_option: str = "online_embedding",
        embedding_model = None
    ):
        
        self.logger.log(
            logging.INFO, f"GenAI {self.llm_model_name} - Embedding {self.embedding_model_name} - CrossEncoder {self.cross_encoder_model_name}\n"
        )

        messages = self.format_rag_message(
            input_text[-1].message,
            token_budget=self.llm_max_length - 1000
        )

        response = await self.llm_client.chat.completions.create(
            model=self.llm_model_name,
            messages=messages,
            temperature=self.llm_temperature,
            stream=True
        )

        text_response = ""
        text_response_full = ""

        async for point in response:
            text_response = point.choices[0].delta.content
            text_response_full += text_response if text_response is not None else ''
            yield text_response
        
        """
        start_time = time.time()
        timestamp_begin = 0
        full_answer = ''

        timestamp_end = time.time() - start_time
        self.db.set_user_log(
            user_id=user_id,
            room_id=room_id,
            question=input_text[-1].message,
            answer=full_answer,
            timestamp_begin=timestamp_begin,
            timestamp_end=timestamp_end
        )
        """

    async def test_bot(
        self,
        input_text: str
    ):
        messages = self.format_rag_message(
            input_text,
            token_budget=self.llm_max_length - 1000
        )

        response = await self.llm_client.chat.completions.create(
            model=self.llm_model_name,
            messages=messages,
            temperature=self.llm_temperature,
            stream=True
        )

        text_response = ""
        text_response_full = ""

        async for point in response:
            text_response = point.choices[0].delta.content
            text_response_full += text_response if text_response is not None else ''
            yield text_response

    def export_question_data(self, query, answer, cross_encoder_model, before, after, score_after):
        new_data = pd.DataFrame({"query": [query], "answer": [answer], "crossEncodeModel": [cross_encoder_model], "docs_before_rerank": [before], "score_after": [score_after], "docs_after_rerank": [after]})

        question_csv = "logs/question_answer.csv"
        if os.path.exists(question_csv):
            df = pd.read_csv(question_csv)
            df = pd.concat([df, new_data])
            df.to_csv(question_csv, index=False)
        else:
            new_data.to_csv(question_csv, index=False)