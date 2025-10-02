import pathlib
import chromadb
from chromadb.utils import embedding_functions

def query_car_reviews():
    """Query existing ChromaDB collection for car review"""

    # Configuration
    CHROMA_PATH = pathlib.Path("car_review_embeddings")
    EMBEDDING_FUNC_NAME = "multi-qa-MiniLM-L6-cos-v1"
    COLLECTION_NAME ="car_reviews"

    # Connect to existing CromaDB
    client = chromadb.PersistentClient(CHROMA_PATH)

    # Set up same embedding function
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name = EMBEDDING_FUNC_NAME
    )

    # Get the existing collection
    collection = client.get_collection(name=COLLECTION_NAME,embedding_function=embedding_func)

    great_reviews = collection.query(
        query_texts = ["Find me positive reviews that discuss car's performance"],
        n_results = 5,
        include = ["documents","distances","metadatas"]
    )

    print(great_reviews["documents"][0][0])
    print(type(great_reviews))
    

if __name__ == "__main__":
    query_car_reviews()