import asyncio
import io

import PIL
from flask import Blueprint, jsonify, request
from PIL import Image
from werkzeug.utils import secure_filename

from src.api.dependencies import deps
from src.config import api_config as config
from src.config.logs import logger

search_route = Blueprint("search_route", __name__)

def load_uploaded_image(file_storage):
    filename = secure_filename(file_storage.filename or "")
    if not filename:
        return None, None
    try:
        image = Image.open(io.BytesIO(file_storage.read())).convert("RGB")
        return filename, image
    except (PIL.UnidentifiedImageError, OSError):
        logger.error("Failed to load image %s", filename)
        return None, None



@search_route.route("/health", methods=["GET"])
def health_check():
    return jsonify(
        {
            "status": "healthy",
            "model": getattr(deps.model, "model_name", "SigLIP"),
            "device": deps.device,
            "qdrant": "connected",
            "sqlite": "connected",
        }
    )


@search_route.route("/search", methods=["POST"])
def search():
    try:
        raw = request.form.get("top_k") or request.args.get("top_k") or config.DEFAULT_TOP_K
        top_k = int(raw)
    except ValueError:
        return jsonify({"error": "top_k must be an integer"}), 400

    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No 'image' field found."}), 400

    filename, image = load_uploaded_image(file)
    if image is None:
        return jsonify({"error": f"Invalid image. Supported: {', '.join(config.SUPPORTED_EXTENSIONS)}"}), 400

    try:
        import time
        t0 = time.time()
        query_embedding = deps.model.get_image_embedding(image)
        t1 = time.time()
        logger.info("Embedding took %.3fs on device=%s", t1 - t0, deps.device)

        query_embedding = query_embedding.flatten().tolist()
        search_results = asyncio.run(deps.qdrant_repo.search_vectors(query_embedding, top_k))
        
        results = []
        for i, point in enumerate(search_results, start=0):
            furniture_id = point.payload.get("external_id")
            if not furniture_id:
                continue
                
            product = deps.crud.get_furniture_by_id(int(furniture_id))
            if product:
                results.append({
                    "rank": i,
                    "id": product.id,
                    "name": product.name,
                    "category": product.category,
                    "material": product.material,
                    "style": product.style,
                    "price": product.price,
                    "width": product.width,
                    "height": product.height,
                    "depth": product.depth,
                    "image_path": str(config.IMAGES_DIR / product.product_image),
                    "similarity": point.score
                })

        return jsonify(
            {
                "status": "success",
                "filename": filename,
                "top_k": top_k,
                "results": results,
            }
        )
    except (RuntimeError, ValueError) as exc:
        logger.exception("Search failed for %s", filename)
        return jsonify({"error": "Failed to process image.", "details": str(exc)}), 500


