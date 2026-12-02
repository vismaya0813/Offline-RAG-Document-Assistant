import json

CONFIGURE_FILE          = "config.json"

class EmbeddingConfig:
    #EMBEDDING_v1 = "embeddings-index-v1"
    #EMBEDDING_v2 = "embeddings-index-v2"
    EMBEDDING_v1 = "embedding_v1"
    EMBEDDING_v2 = "embedding_v2"

class EmbeddingData:
    def __init__(self):
        # Init base config
        self.base_config = self.int_base_config()

    def int_base_config(self):
        with open(CONFIGURE_FILE, "r") as file:
            return json.load(file)

    def get_embedding_index(self, embedding_type):
        if embedding_type not in vars(EmbeddingConfig).values():
            raise ValueError(f"Invalid embedding type: {embedding_type}")
        return self.base_config[embedding_type]["index_name"]

    def get_embedding_path(self, embedding_type):
        if embedding_type not in vars(EmbeddingConfig).values():
            raise ValueError(f"Invalid embedding type: {embedding_type}")
        return self.base_config[embedding_type]["embedding_path"]
    
    def get_vector_dim(self, embedding_type):
        if embedding_type not in vars(EmbeddingConfig).values():
            raise ValueError(f"Invalid embedding type: {embedding_type}")
        return self.base_config[embedding_type]["vector_dim"]

    def get_prefix(self, embedding_type):
        if embedding_type not in vars(EmbeddingConfig).values():
            raise ValueError(f"Invalid embedding type: {embedding_type}")
        return self.base_config[embedding_type]["prefix"]
