import asyncio
import io
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv
from flask import Blueprint, jsonify, request
from PIL import Image, UnidentifiedImageError

from src.api.dependencies import deps

load_dotenv()  # reads QDRANT_HOST / QDRANT_PORT from the .env file

update_and_delete_route = Blueprint("update_and_delete_route", __name__)



# Folder where the actual product images live
# Resolves to: <project_root>/data/raw/furniture data/database_images
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STORAGE_DIR = os.path.join(_PROJECT_ROOT, "data", "raw", "furniture data", "database_images")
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

@update_and_delete_route.route("/items", methods=["GET"])
def get_all_items():
    items = deps.crud.get_all_furniture()
    return jsonify({"items": [item_to_dict(i) for i in items]})


@update_and_delete_route.route("/items/<int:item_id>", methods=["GET"])
def get_item(item_id):
    item = deps.crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({"error": "Item not found"}), 404

    return jsonify({"item": item_to_dict(item)})



@update_and_delete_route.route("/items/<int:item_id>/data", methods=["PATCH"])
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


    item = deps.crud.update_furniture(item_id, **fields)

    if item is None:
        return jsonify({"error": "Item not found"}), 404

    return jsonify({
        "message": "Data updated successfully",
        "item": item_to_dict(item)
    })


@update_and_delete_route.route("/items/<int:item_id>/image", methods=["PUT"])
def update_item_image(item_id):
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    image_bytes = file.read()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Invalid image file"}), 400

    # Check if the item exists
    item = deps.crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({"error": "Item not found"}), 404

    # Save the new image
    saved_filename = save_uploaded_file(file, image_bytes)

    try:
        # Compute the embedding
        embedding = deps.model.get_image_embedding(image)

        # Update SQLite (image changed -> processed = False)
        deps.crud.update_furniture(
            item_id,
            product_image=saved_filename,
            processed=False,
        )

        # Update the vector in Qdrant
        asyncio.run(
            deps.qdrant_repo.update_vector(
                str(item_id),
                embedding.tolist(),
                {"name": item.name},
            )
        )

        # Mark the item as processed
        updated_item = deps.crud.update_furniture(
            item_id,
            processed=True,
        )

        return jsonify({
            "message": "Image and embedding updated successfully",
            "item": item_to_dict(updated_item),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    
@update_and_delete_route.route("/items/<int:item_id>", methods=["DELETE"])
def delete_item(item_id):
    # Retrieve the item from SQLite
    item = deps.crud.get_furniture_by_id(item_id)

    if item is None:
        return jsonify({"error": "Item not found"}), 404

    # Delete the vector from Qdrant
    try:
        asyncio.run(deps.qdrant_repo.delete_vector(str(item_id)))
    except Exception as e:
        return jsonify({"error": f"Failed to delete vector: {e!s}"}), 500

    # Delete the item from SQLite
    if not deps.crud.delete_furniture(item_id):
        return jsonify({"error": "Failed to delete item from the database"}), 500

    response = {"message": "Item deleted successfully"}

    return jsonify(response)
