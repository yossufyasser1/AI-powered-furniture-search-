import asyncio
import io
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv
from flask import Flask, request, jsonify
from PIL import Image

from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.collection_manager import CollectionManager
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.models.siglip import SigLIPEmbedder

load_dotenv()  # reads QDRANT_HOST / QDRANT_PORT from the .env file

app = Flask(__name__)

# Setup Qdrant connection and collection
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", 6333))
COLLECTION_NAME = "furniture_"

# Load the embedding model
embedder = SigLIPEmbedder(device="cpu")
embedder.load_model()

VECTOR_SIZE = embedder.model.config.vision_config.hidden_size

# Connect to Qdrant and make sure the collection exists
qdrant_connection = QdrantConnection(host=QDRANT_HOST, port=QDRANT_PORT)
qdrant_client = qdrant_connection.get_client()
collection_manager = CollectionManager(qdrant_client)
asyncio.run(collection_manager.create_collection(COLLECTION_NAME, VECTOR_SIZE))

vector_repo = QdrantRepo(qdrant_client, COLLECTION_NAME)

# It ties furnitureCRUD (SQLite) + QdrantRepo (vectors) together
crud = furnitureCRUD()


collection_manager = CollectionManager(qdrant_client)
asyncio.run(
    collection_manager.create_collection(
        COLLECTION_NAME,
        VECTOR_SIZE
    )
)

vector_repo = QdrantRepo(qdrant_client, COLLECTION_NAME)

# Folder where the actual product images live
STORAGE_DIR = r"D:\Intern\furniture data\database_images"
os.makedirs(STORAGE_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp","jfif"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_uploaded_file(file, image_bytes: bytes) -> str:
    """Saves the image to disk and returns the filename (stored in product_image)."""
    saved_path = os.path.join(STORAGE_DIR, file.filename)
    with open(saved_path, "wb") as f:
        f.write(image_bytes)
    return file.filename


def parse_float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def item_to_dict(item):
    return {
        "id": item.id,
        "name": item.name,
        "category": item.category,
        "width": item.width,
        "height": item.height,
        "depth": item.depth,
        "material": item.material,
        "price": item.price,
        "style": item.style,
        "processed": item.processed,
        "product_image": item.product_image,
    }


# API Endpoints

@app.route("/items", methods=["GET"])
def get_all_items():
    items = crud.get_all_furniture()
    return jsonify({"items": [item_to_dict(i) for i in items]})


@app.route("/items/<int:item_id>", methods=["GET"])
def get_item(item_id):
    item = crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({"error": "Item not found"}), 404

    return jsonify({"item": item_to_dict(item)})



@app.route("/items/<int:item_id>/data", methods=["PATCH"])
def update_item_data(item_id):
    fields = {
        "name": request.form.get("name"),
        "category": request.form.get("category"),
        "material": request.form.get("material"),
        "style": request.form.get("style"),
        "width": parse_float(request.form.get("width")),
        "height": parse_float(request.form.get("height")),
        "depth": parse_float(request.form.get("depth")),
        "price": parse_float(request.form.get("price")),
    }
    fields = {k: v for k, v in fields.items() if v is not None}


    item = crud.update_furniture(item_id, **fields)

    if item is None:
        return jsonify({"error": "Item not found"}), 404

    return jsonify({
        "message": "Data updated successfully",
        "item": item_to_dict(item)
    })


@app.route("/items/<int:item_id>/image", methods=["PUT"])
def update_item_image(item_id):
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    image_bytes = file.read()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return jsonify({"error": "Invalid image file"}), 400

    # Check if the item exists
    item = crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({"error": "Item not found"}), 404

    # Save the new image
    saved_filename = save_uploaded_file(file, image_bytes)

    try:
        # Compute the embedding
        embedding = embedder.get_image_embedding(image)

        # Update SQLite (image changed -> processed = False)
        crud.update_furniture(
            item_id,
            product_image=saved_filename,
            processed=False,
        )

        # Update the vector in Qdrant
        asyncio.run(
            vector_repo.update_vector(
                str(item_id),
                embedding.tolist(),
                {"name": item.name},
            )
        )

        # Mark the item as processed
        updated_item = crud.update_furniture(
            item_id,
            processed=True,
        )

        return jsonify({
            "message": "Image and embedding updated successfully",
            "item": item_to_dict(updated_item),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    
@app.route("/items/<int:item_id>", methods=["DELETE"])
def delete_item(item_id):
    # Retrieve the item from SQLite
    item = crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({"error": "Item not found"}), 404

    image_filename = item.product_image

    # Delete the vector from Qdrant
    try:
        asyncio.run(vector_repo.delete_vector(str(item_id)))
    except Exception as e:
        return jsonify({"error": f"Failed to delete vector: {str(e)}"}), 500

    # Delete the item from SQLite
    if not crud.delete_furniture(item_id):
        return jsonify({"error": "Failed to delete item"}), 500

    response = {"message": "Item deleted successfully"}

    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
