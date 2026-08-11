import torch
from flask import Flask

from src.config import api_config as config
from src.config.logs import logger
from src.config.settings import settings
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.models.siglip import SigLIPEmbedder
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD

from src.api.dependencies import deps
from src.routes.fur_index_pipeline import fur_index_pipeline_route
from src.routes.ingestion_and_migration import ingestion_route, ingestion_route_bulk
from src.routes.search_api import search_route
from src.routes.update_route import update_and_delete_route

_startup_tasks = []

def on_startup(func):
    _startup_tasks.append(func)
    return func

def init_app():
    for task in _startup_tasks:
        logger.info("Running startup task: %s", task.__name__)
        task()

@on_startup
def init_dependencies():
    deps.device = "cuda" if torch.cuda.is_available() else "cpu"
    deps.model = SigLIPEmbedder(device=deps.device)
    try:
        logger.info("Loading SigLIP model on device: %s", deps.device)
        deps.model.load_model()
        logger.info("SigLIP model loaded successfully.")
    except (OSError, RuntimeError) as exc:
        logger.exception("Startup initialization failed: %s", exc)

    try:
        deps.crud = furnitureCRUD()
        logger.info("furnitureCRUD instance created successfully")
    except (OSError, ValueError) as e:
        logger.error("Error creating furnitureCRUD instance: %s", e)

    try:
        qdrant_conn = QdrantConnection(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
        deps.qdrant_client = qdrant_conn.get_client()
        deps.qdrant_repo = QdrantRepo(deps.qdrant_client, collection_name="furniture-test")
        logger.info("Qdrant connection and repo initialized successfully.")
    except (OSError, ValueError) as e:
        logger.exception("Failed to initialize database connections: %s", e)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

app.register_blueprint(search_route)
app.register_blueprint(fur_index_pipeline_route)
app.register_blueprint(ingestion_route)
app.register_blueprint(update_and_delete_route)
app.register_blueprint(ingestion_route_bulk)

init_app()

if __name__ == "__main__":
    app.run(debug=True, port=5000)