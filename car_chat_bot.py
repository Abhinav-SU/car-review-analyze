import os
import json
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_PATH = "data/archive/*"
CHROMA_PATH = "car_review_embeddings"
EMBEDDING_FUNC_NAME = "multi-qa-MiniLM-L6-cos-v1"
COLLECTION_NAME = "car_reviews"

with open("config.json", mode="r") as json_file:
    config_data = json.load(json_file)

# Initialize OpenAI client (new API)
openai_client = OpenAI(api_key=config_data.get("openai-secret-key"))

client = chromadb.PersistentClient(CHROMA_PATH)
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_FUNC_NAME
)

collection = client.get_collection(
    name=COLLECTION_NAME, embedding_function=embedding_func
)

context = """
You are a customer success employee at a large
 car dealership. Use the following car reviews
 to answer questions: {}
"""

question = """
Based on these positive reviews, identify and explain the top factors 
that drive customer satisfaction at our dealership. 
Format your response as a numbered list.
"""

good_reviews = collection.query(
    query_texts=[question],
    n_results=10,
    include=["documents"],
    where={"Rating": {"$gte": 3}},
)

reviews_str = ",".join(good_reviews["documents"][0])

good_review_summaries = openai_client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "system", "content": context.format(reviews_str)},
        {"role": "user", "content": question},
    ],
    temperature=0,
    n=1,
)

# Get the response content
response_text = good_review_summaries.choices[0].message.content

# Option: Remove markdown formatting
clean_text = response_text.replace("**", "").replace("*", "")

print("="*50)
print("CUSTOMER SATISFACTION ANALYSIS")
print("="*50)
print(clean_text)

# === POOR REVIEWS ANALYSIS ===
print("\n" + "="*50)
print("POOR REVIEWS ANALYSIS")
print("="*50)

question_poor = """
Based on these negative reviews, identify and explain the top issues 
and concerns customers have with our dealership. 
Format your response as a numbered list.
"""

poor_reviews = collection.query(
    query_texts=[question_poor],
    n_results=5,
    include=["documents"],
    where={"Rating": {"$lte": 3}},
)

poor_reviews_str = ",".join(poor_reviews["documents"][0])

poor_review_analysis = openai_client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "system", "content": context.format(poor_reviews_str)},
        {"role": "user", "content": question_poor},
    ],
    temperature=0,
    n=1,
)

# Clean up poor review analysis
poor_response_text = poor_review_analysis.choices[0].message.content
poor_clean_text = poor_response_text.replace("**", "").replace("*", "")

print(poor_clean_text)