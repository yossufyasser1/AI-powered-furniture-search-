import asyncio
from src.config.logs import logger
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.preprocessing.nlp_pipeline import FurnitureNLPPipeline
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.LLM.LLM_providers.cohere_provider import CohereProvider
import json

import os

class FurnitureCohereRetriever:
    def __init__(self):
        self.crud = furnitureCRUD()
        self.records = self.crud.get_all_furniture()
        self.nlp = FurnitureNLPPipeline()
     
            
        logger.info("Initializing Cohere Retriever and vector database")
        self.embedder = CohereProvider(api_key="XHZkNYmZdTMi8J7oRr6KLHJSB2mW8d3wrsbRTNa9")
        self.connection = QdrantConnection(
             host=os.getenv("QDRANT_HOST", "localhost"),
             port=int(os.getenv("QDRANT_PORT", "6333"))
            )
        self.repo = QdrantRepo(client=self.connection.get_client(), collection_name="furniture-text-vector-db")

    async def search_async(self, query: str, top_k: int):
        embedding_response = self.embedder.embed(query)
        query_embedding = embedding_response.embedding
        results = await self.repo.search_vectors(query_vector=query_embedding, top_k=top_k)
        return results

    def search(self, query: str, top_k: int = 5):

        pipeline_result = self.nlp.process_query(query)
        if not pipeline_result["is_relevant"]:
            return json.dumps([])

        cleaned_query = pipeline_result["processed_text"]

            
        logger.info(f"Cohere searching for: '{cleaned_query}'")
        
        search_results = asyncio.run(self.search_async(cleaned_query, top_k))
        
        results = []
        for res in search_results:
            payload = res.payload

            # Price is stored directly in the Qdrant payload as 'price'
            # 'furniture_id' is the SQLite id (payload key set during ingestion)
            price = payload.get("price")
            furniture_id = payload.get("furniture_id")

            # Fallback to SQLite if payload price is missing
            if price is None and furniture_id is not None:
                db_item = self.crud.get_furniture_by_id(furniture_id)
                price = db_item.price if db_item else None

            results.append({
                "id": furniture_id,
                "name": payload.get("name"),
                "category": payload.get("category"),
                "material": payload.get("material"),
                "style": payload.get("style"),
                "price": price,
                "product_image": payload.get("product_image", ""),
                "cohere_score": round(float(res.score), 4),
            })
            
        logger.info(f"Cohere returned {len(results)} results for query: '{query}'")
        return json.dumps(results, indent=4)
    def get_options(self, item_id: str):
        pass
        
if __name__ == "__main__":

    
    retriever = FurnitureCohereRetriever()

    test_query = "Scandinavian wooden chair"
    print(f"Testing query: {test_query}'\n")
    results = retriever.search(test_query, top_k=3)
    print("\nRESULTS\n")
    print(results)

    
    test_query = "\nModern wooden staff desk"
    print(f"Testing query: {test_query}'\n")
    results = retriever.search(test_query, top_k=3) 
    print("\nRESULTS\n")
    print(results)
     
    test_query = "\nModern leather office chair"
    print(f"Testing query: {test_query}'\n")
    results = retriever.search(test_query, top_k=3)
    print("\nRESULTS\n")
    print(results)
