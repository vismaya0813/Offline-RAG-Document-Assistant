import os
#import re
import json
import logging
#import tiktoken
#import reranker
#import httpx
from openai import AsyncOpenAI, OpenAI
from abc import ABC, abstractmethod

# Default setting
CONFIGURE_FILE          = "config_v1.json"
GPT_MODEL               = "gpt-3.5-turbo-1106"
EMBEDDING_MODEL         = "jina-embeddings-v2-base-en"#"text-embedding-ada-002"
GPT_MODEL_PRICE_INPUT   = 0.001
GPT_MODEL_PRICE_OUTPUT  = 0.002
CONVERSATION            = True
CHAT_HISTORY_FILE       = "logs/chat_history.txt"

#os.environ['REQUESTS_CA_BUNDLE'] = "/path/to/custom/ca_certificate.pem"
#os.environ['TIKTOKEN_CACHE_DIR'] = 'tiktoken'


class EmbeddingConfig:
    ONLINE_EMBEDDING = "embeddings-index-v1"
    OFFLINE_EMBEDDING = "embeddings-index-v2"
    

class CoreBot(ABC):
    def __init__(self,
                server_key: str,
                llm_url: str,
                embedding_url: str,
                database,
                cross_encode=None
        ):
        self.server_key = server_key
        self.llm_url = llm_url
        self.embedding_url = embedding_url
        self.database = database
        self.cross_encode = cross_encode
        
        # Init base config
        self.base_config = self.int_base_config()

        """
            Init openai key
            And set certificate for httpx client
            Only enable this in the production environment.
        openai.api_key = self.open_ai_keys[0]
        http_client = httpx.Client(verify='/etc/ssl/certs/ca-certificates.crt')
        http_async_client = httpx.AsyncClient(verify='/etc/ssl/certs/ca-certificates.crt')
        self.openai_client = OpenAI(api_key=self.open_ai_keys[0], http_client=http_client)
        self.async_openai_client = AsyncOpenAI(api_key=self.open_ai_keys[0], http_client=http_async_client)
        """
        print(f"LLM URL: {self.llm_url}")
        print(f"Embedding URL: {self.embedding_url}")
        self.openai_client = OpenAI(base_url=self.llm_url, api_key=self.server_key)
        self.llm_client = AsyncOpenAI(base_url=self.llm_url, api_key=self.server_key)
        self.embedding_client = OpenAI(base_url=self.embedding_url, api_key=self.server_key)

    def init_logger(self, file):
        if not os.path.exists(os.path.dirname(file)):
            os.makedirs(os.path.dirname(file), exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG)
        file_handler = logging.FileHandler(file)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)  
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

    def int_base_config(self):
        with open(CONFIGURE_FILE, "r") as file:
            return json.load(file)

    @abstractmethod
    def get_embedding_index(self, embedding_type: str) -> str:
        """
        Returns the embedding index name based on the embedding type.
        This method should be implemented by subclasses to provide the actual functionality.
        """
        pass
    
    @abstractmethod
    def get_vector_dim(self, embedding_type: str) -> int:
        """
        Returns the vector dimension for the specified embedding type.
        This method should be implemented by subclasses to provide the actual functionality.
        """
        pass

    @abstractmethod
    def get_prefix(self, embedding_type: str) -> str:
        """
        Returns the prefix for the specified embedding type.
        This method should be implemented by subclasses to provide the actual functionality.
        """
        pass
        
    @abstractmethod
    def get_key_words_list(self) -> dict:
        """
        Returns a dictionary of key words and their meanings.
        This method should be implemented by subclasses to provide the actual functionality.
        """
        pass

    @abstractmethod
    def init_tokenizer(self, model: str) -> None:
        """
        Initializes the tokenizer for the specified model.
        This method should be implemented by subclasses to provide the actual functionality.
        Args:
            model (str): The model name for which to initialize the tokenizer.
        Returns:
            None
        """
        pass

    @abstractmethod
    def get_num_tokens(self, text: str, model: str) -> int:
        """
        Returns the number of tokens in a string for the specified model.
        This method should be implemented by subclasses to provide the actual functionality.
        Args:
            text (str): The input text to count tokens for.
            model (str): The model name to use for token counting.
        Returns:
            int: The number of tokens in the input text.
        """
        pass
    
    @abstractmethod
    def strings_ranked_by_relatedness(
        self,   
        query: str,
        database: object,
        top_n: int = 20
    ) -> tuple[list[str], list[float]]:
        """
        Returns a list of strings and relatednesses, sorted from most related to least.
        This method should be implemented by subclasses to provide the actual functionality.
        Args:
            query (str): The query string to search for.
            database: The database object to perform the search on.
            top_n (int): The number of top results to return.
        Returns:
            tuple: A tuple containing a list of strings and a list of relatedness scores.
        """    
        pass
    
    @abstractmethod
    def export_question_data(self, query, answer, cross_encoder_model, before, after, score_after) -> None:
        """
        Exports question data to a file.
        This method should be implemented by subclasses to provide the actual functionality.
        Args:
            query (str): The query string.
            answer (str): The answer string.
            cross_encoder_model: The cross-encoder model used for scoring.
            before: Data before processing.
            after: Data after processing.
            score_after: Scores after processing.
        Returns:
            None
        """
        pass
