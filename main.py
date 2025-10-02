import pathlib
from car_data_etl import prepare_car_reviews_data
from chroma_utils import build_chroma_collection

def main():
    # Configuration
    DATA_PATH = pathlib.Path("data/archive/")  
    CHROMA_PATH = pathlib.Path("car_review_embeddings")
    EMBEDDING_FUNC_NAME = "multi-qa-MiniLM-L6-cos-v1" 
    COLLECTION_NAME = "car_reviews"
    
    print("Starting car review analysis...")
    
    # Step 1: Prepare the data
    print("Preparing car review data...")
    chroma_car_reviews_dict = prepare_car_reviews_data(DATA_PATH)
    print(f"Processed {len(chroma_car_reviews_dict['documents'])} reviews")
    
    # Step 2: Build ChromaDB collection
    print("Building ChromaDB collection...")
    build_chroma_collection(
        chroma_path=CHROMA_PATH,
        collection_name=COLLECTION_NAME,
        embedding_func_name=EMBEDDING_FUNC_NAME,
        ids=chroma_car_reviews_dict["ids"],
        documents=chroma_car_reviews_dict["documents"],
        metadatas=chroma_car_reviews_dict["metadata"]
    )
    
    print("Analysis complete!")

if __name__ == "__main__":
    main()