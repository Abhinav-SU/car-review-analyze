import pathlib
import chromadb
from chromadb.utils import embedding_functions

def query_car_reviews():
    """Query the existing ChromaDB collection for car reviews"""
    
    # Configuration (same as main.py)
    CHROMA_PATH = pathlib.Path("car_review_embeddings")
    EMBEDDING_FUNC_NAME = "multi-qa-MiniLM-L6-cos-v1"
    COLLECTION_NAME = "car_reviews"
    
    print("Connecting to ChromaDB...")
    
    # Connect to existing ChromaDB
    client = chromadb.PersistentClient(CHROMA_PATH)
    
    # Set up the same embedding function
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_FUNC_NAME
    )
    
    # Get the existing collection
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_func)
    
    print(f"Collection '{COLLECTION_NAME}' loaded successfully!")
    print(f"Collection contains {collection.count()} reviews")
    
    # Query for great reviews
    print("\nSearching for positive performance reviews...")
    great_reviews = collection.query(
        query_texts=["Find me some positive reviews that discuss the car's performance"],
        n_results=5,
        include=["documents", "distances", "metadatas"]
    )
    
    # Display results
    print("\n" + "="*50)
    print("TOP POSITIVE PERFORMANCE REVIEWS:")
    print("="*50)
    
    for i, (doc, distance, metadata) in enumerate(zip(
        great_reviews["documents"][0], 
        great_reviews["distances"][0], 
        great_reviews["metadatas"][0]
    )):
        print(f"\n--- Review #{i+1} (Similarity: {1-distance:.3f}) ---")
        print(f"Rating: {metadata.get('Rating', 'N/A')}")
        print(f"Vehicle: {metadata.get('Vehicle_Model', 'N/A')} ({metadata.get('Vehicle_Year', 'N/A')})")
        print(f"Review: {doc}")
        print("-" * 40)

def search_custom_query(query_text, n_results=3):
    """Search for custom queries"""
    CHROMA_PATH = pathlib.Path("car_review_embeddings")
    EMBEDDING_FUNC_NAME = "multi-qa-MiniLM-L6-cos-v1"
    COLLECTION_NAME = "car_reviews"
    
    client = chromadb.PersistentClient(CHROMA_PATH)
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_FUNC_NAME
    )
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_func)
    
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results,
        include=["documents", "distances", "metadatas"]
    )
    
    print(f"\n=== Results for: '{query_text}' ===")
    for i, (doc, distance, metadata) in enumerate(zip(
        results["documents"][0], 
        results["distances"][0], 
        results["metadatas"][0]
    )):
        print(f"\n{i+1}. (Similarity: {1-distance:.3f})")
        print(f"   {doc}")

if __name__ == "__main__":
    # Run the main query function
    query_car_reviews()
    
    # Example of custom searches
    print("\n" + "="*60)
    print("CUSTOM SEARCHES:")
    print("="*60)
    
    search_custom_query("reliable and fuel efficient", 3)
    search_custom_query("problems with engine or transmission", 3)
    search_custom_query("comfortable interior and good for families", 3)