import logging
import asyncio

from src.config.settings import settings

from src.database.qdrant.collection_manager import CollectionManager
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.LLM.LLM_providers.cohere_provider import CohereProvider
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD

logger = logging.getLogger(__name__)

COLLECTION_NAME = "furniture-text-vector-db"
COHERE_VECTOR_SIZE = 1536
BATCH_SIZE = 98

def build_furniture_text(item) -> str:
    return (
        f"Name: {item.name}. "
        f"Category: {item.normalized_category}. "
        f"Material: {item.normalized_material}. "
        f"Style: {item.style}."
    )

async def run():

    crud = furnitureCRUD()

    # Get all furniture from SQLite
    rows = crud.get_all_furniture()

    if not rows:
        print("No furniture found.")
        return

    # Cohere
    cohere_provider = CohereProvider(
        api_key=settings.COHERE_API_KEY
    )

    # Qdrant connection
    conn = QdrantConnection(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT
    )

    client = conn.get_client()
    collection_manager = CollectionManager(client)

    # Create collection
    await collection_manager.create_collection(
        COLLECTION_NAME,
        COHERE_VECTOR_SIZE
    )

    repo = QdrantRepo(
        client,
        COLLECTION_NAME
    )

    # Counters
    indexed = 0
    already_exists = 0
    skipped = 0

    # Find items that need embeddings
    pending_items = []

    for item in rows:

        try:

            existing_vector = await repo.retrieve_vector(
                str(item.id)
            )

        except Exception:

            skipped += 1
            continue

        if existing_vector is not None:

            already_exists += 1

            continue

        pending_items.append(item)

    # Process pending items in batches
    for batch_start in range(0, len(pending_items), BATCH_SIZE):

        batch = pending_items[
            batch_start:batch_start + BATCH_SIZE
        ]

        batch_number = (
            batch_start // BATCH_SIZE
        ) + 1

        total_batches = (
            len(pending_items) + BATCH_SIZE - 1
        ) // BATCH_SIZE

        logger.info(
            "Processing Cohere batch %d/%d (%d items)",
            batch_number,
            total_batches,
            len(batch)
        )

        # Build texts
        texts = [
            build_furniture_text(item) for item in batch
        ]

        # Generate embeddings
        try:
            embeddings = cohere_provider.embed_batch(
                texts
            )

            if len(embeddings) != len(batch):
                raise ValueError(
                    f"Cohere returned {len(embeddings)} embeddings "
                    f"for {len(batch)} items"
                )

        except Exception:
            logger.exception(
                "Cohere batch %d/%d failed",
                batch_number,
                total_batches
            )

            skipped += len(batch)
            continue

        # Save embeddings to Qdrant
        for item, embedding in zip(batch, embeddings):

            payload = {
                "id": item.id,
                "name": item.name,
                "category": item.category,
                "width": item.width,
                "height": item.height,
                "depth": item.depth,
                "material": item.material,
                "style": item.style,
                "price": item.price,
                "normalized_category": item.normalized_category,
                "normalized_material": item.normalized_material,
                "external_id": str(item.id),
            }

            try:

                await repo.add_vector(
                    vector_id=str(item.id),
                    vector_data=embedding,
                    payload=payload
                )

                indexed += 1

            except Exception:

                logger.exception(
                    "Failed to store embedding "
                    "for furniture id=%s",
                    item.id
                )

                skipped += 1
                continue

    logger.info(
        "Text indexing completed. "
        "New=%d | Already exists=%d | Skipped=%d",
        indexed,
        already_exists,
        skipped
    )

    return {
        "total_rows": len(rows),
        "indexed": indexed,
        "already_exists": already_exists,
        "skipped": skipped,
        "collection_points": info.points_count
    }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())