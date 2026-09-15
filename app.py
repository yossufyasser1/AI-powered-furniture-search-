import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from flask import Flask

from src.api.dependencies import initialize_dependencies
from src.config import api_config as config
from src.routes.fur_index_pipeline import fur_index_pipeline_route
from src.routes.ingestion_and_migration import ingestion_route, ingestion_route_bulk
from src.routes.search_api import search_route
from src.routes.update_route import update_and_delete_route
from src.routes.chatbot_route import chatbot_route

app = Flask(__name__)

initialize_dependencies(app)

app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH


app.register_blueprint(search_route)
app.register_blueprint(fur_index_pipeline_route)
app.register_blueprint(ingestion_route)
app.register_blueprint(update_and_delete_route)
app.register_blueprint(ingestion_route_bulk)
app.register_blueprint(chatbot_route)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
