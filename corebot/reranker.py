import os
from sentence_transformers import CrossEncoder, SentenceTransformer
import numpy as np
import time
import tiktoken
from torch import nn
import pandas as pd
from transformers import AutoModel, AutoConfig

GPT_MODEL              = "gpt-3.5-turbo"
os.environ['TIKTOKEN_CACHE_DIR'] = 'tiktoken'

def log_info(msg:str):
    with open("logs/cost_QA.txt", "a", encoding="utf-8") as file:
        file.write(msg)

def num_tokens(text:str, model:str = GPT_MODEL) -> int:
    """Return the number of tokens in a string."""
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

def init_model(model_load:str ='cross-encoder/ms-marco-MiniLM-L-12-v2'):
    if not isinstance(model_load, list):
        model = CrossEncoder(model_load, max_length=512)
        return model 

    models = []
    for listmodel in model_load:
        models.append(CrossEncoder(listmodel, max_length=512))
    
    return models

def show_df(related_docs_list:list, index_list=None, score=None):
    #query_list = [query for i in range(0,len(related_docs_list))]
    
    index_list = [i for i in range(0,len(related_docs_list))] if not index_list else index_list

    if not score:
        output_df = pd.DataFrame({"index":index_list, "related_doc": related_docs_list})
        score_df = None
    else:
        output_df = pd.DataFrame({"index":index_list, "related_doc": related_docs_list})
        score_df = pd.DataFrame({"index":index_list, "score": score})
    pd.set_option('display.max_colwidth', 300)

    # Convert the DataFrame to a string and print it
    return str(output_df), str(score_df)

def predict_relevant(str_one:str, str_two:str, model: CrossEncoder):
    similarity_scores = model.predict([[str_one, str_two]], activation_fct=nn.Sigmoid())
    print(similarity_scores)

def start_predict(query, new_list, model):
    sentence_combinations = [[query, corpus_sentence] for corpus_sentence in new_list]

    # list related documents before using reranking
    documents_before_rerank, _ = show_df(new_list)

    log_info("Start predict")
    start_time = time.time()
    similarity_scores = model.predict(sentence_combinations, activation_fn=nn.Sigmoid())
    end_time = time.time()

    sorted_x = sorted([(value, i) for i, value in enumerate(similarity_scores)], reverse=True)

    #log_info("Sorted x:")
    #print([pair[0] for pair in sorted_x])

    #log_info("List of pairs [value, order]:")
    #log_info(str(sorted_x))

    original_order = [pair[1] for pair in sorted_x]
    predict_score = [pair[0] for pair in sorted_x]

    token_n = 0
    num = 0
    result = []
    score = []
    for i in range(0,len(original_order)):
        order = original_order[i]
        #log_info(f"{order}======================\n\n")
        #log_info(sentence_combinations[order][-1])
        result.append(sentence_combinations[order][-1])
        score.append(predict_score[i])
        token_n += num_tokens(str(sentence_combinations[order][-1]))
        num += 1
        #print(f"token  .... {token_n} {num}....")


    #for idx in range(len(similarity_scores)):
    #    
    #    print(round(similarity_scores[idx],2))

    elapsed_time = end_time - start_time

    log_info(f"Elapsed time: {elapsed_time}")

    actual_result = result
    documents_after_rerank, score_after_rerank = show_df(actual_result, original_order, score)

    print("Before rerank:\n")
    print(documents_before_rerank)
    print("After rerank:\n")
    print(documents_after_rerank)    

    return actual_result, documents_before_rerank, documents_after_rerank, score_after_rerank
