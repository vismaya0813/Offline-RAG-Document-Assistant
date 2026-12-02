import os
import pandas as pd
from embedding_data import EmbeddingData,EmbeddingConfig
from redis_db import RedisClass

def redis_load_data(database: RedisClass, embedding_type: str | list):
    def load_data(ed: RedisClass, embedding_type):
        index_name = ed.get_embedding_index(embedding_type)
        embeddings_path = ed.get_embedding_path(embedding_type)
        vector_dim = ed.get_vector_dim(embedding_type)
        prefix = ed.get_prefix(embedding_type)

        if database.get_index_info(index_name):
            print(f"Index {index_name} already exists. Skipping loading data for {embedding_type}.")
            return

        print(f"Loading data for {embedding_type}/{index_name} into Redis.")
        
        dataframe = pd.read_csv(embeddings_path)
        if not database.get_index_info(index_name):
            database.create_index(vector_dim, index_name, prefix)
            database.index_documents(index_name, dataframe, prefix)
            print(database.get_index_info(index_name))

    ed = EmbeddingData()
    if isinstance(embedding_type, list):
        for e in embedding_type:
            load_data(ed, e)
    else:
        load_data(ed, e)

def redis_drop_data(database: RedisClass, embedding_type: str | list):
    def drop_data(ed: RedisClass, embedding_type):
        index_name = ed.get_embedding_index(embedding_type)
        database.drop_index(index_name)

    ed = EmbeddingData()
    if isinstance(embedding_type, list):
        for e in embedding_type:
            drop_data(ed, e)
    else:
        drop_data(ed, embedding_type)

embedding_type = [EmbeddingConfig.EMBEDDING_v1, EmbeddingConfig.EMBEDDING_v2]

# main function to load data into Redis
if __name__ == "__main__":

    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", 6379))
    
    database = RedisClass(
        redis_host=redis_host,
        redis_port=redis_port
    )

    print("Loading data into Redis...")
    redis_load_data(database, embedding_type)