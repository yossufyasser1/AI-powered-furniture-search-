import csv

from flask import Blueprint, request

from src.api.dependencies import deps
from src.config.logs import logger
from src.SqliteDatabase.get_csvfiles_and_existing_data import (
    get_csv_files,
    get_exising_furniture,
)
from src.SqliteDatabase.validation import validate_furniture

try:
    logger.info("Flask app is created successfully")
    ingestion_route = Blueprint("ingestion_route", __name__)
    ingestion_route_bulk = Blueprint("ingestion_route_bulk", __name__)
except Exception as e:
    logger.error("Error occurred while creating Flask app: %s", e)




try:
    logger.info("Ingest route is defined successfully")
    files = get_csv_files() 
    existing_furniture = get_exising_furniture()

    @ingestion_route.route("/migrate", methods=["POST"])
    #migrate function to read the csv files and insert the data into the database
    def migrate():

        inserted = 0
        duplicated = 0

        for file in files:

            with open(file, encoding="utf-8") as f:

                reader = csv.DictReader(f)

                for row in reader:

                    furniture_key = (
                        row["furniture_name"].lower().strip(),
                        row["category"].lower().strip(),
                        row["material"].lower().strip(),
                        row["style"].lower().strip(),
                        row["product_image"].lower().strip(),
                        float(row["width"]),
                        float(row["height"]),
                        float(row["depth"]),
                        float(row["price"])
                    )
                    #check if the furniture already exists in the database, if it does, skip it
                    if furniture_key in existing_furniture:
                        duplicated += 1
                        continue

                    deps.crud.create_furniture(
                        name=row["furniture_name"],
                        category=row["category"],
                        width=row["width"],
                        height=row["height"],
                        depth=row["depth"],
                        material=row["material"],
                        price=row["price"],
                        style=row["style"],
                        product_image=row["product_image"]
                    )
                    #add new furniture to the existing furniture set to avoid duplicates in the same ingestion process
                    existing_furniture.add(furniture_key)
                    inserted += 1
                

        return {
            "message": "Finished importing",
            "inserted in the database": inserted,
            "duplicated": duplicated
        }, 200
except Exception as e:
    logger.error("Error occurred while defining migrate route: %s", e)

try:
    logger.info("Ingest furniture route is defined successfully")
    #check types "Validation"
    #return message describes the problem 
    
    @ingestion_route.route("/ingestFurniture", methods=["POST"])

    def ingest_furniture():
        data = request.get_json()
        error = validate_furniture(data)
        if error:
            return {"message": "Validation failed", "error": error}, 400
        try:
            logger.info("Ingest furniture successfully")
            deps.crud.create_furniture(
                name=data["name"],
                category=data["category"],
                width=data["width"],
                height=data["height"],
                depth=data["depth"],
                material=data["material"],
                price=data["price"],
                style=data["style"],
                product_image=data["product_image"]
            )
        except Exception as e:
            logger.error("Error occurred while ingesting furniture: %s", e)
        return {"message": "Furniture added successfully"}, 201
except Exception as e:
    logger.error("Error occurred while defining ingestFurniture route: %s", e)

try:
    logger.info("Ingest furniture bulk route is defined successfully")

    @ingestion_route_bulk.route("/ingestFurnitureBulk", methods=["POST"])
    def ingest_furniture_bulk():

        Bulk_data = request.get_json()

        # Check that the request contains a list
        if not isinstance(Bulk_data, list):
            return {
                "message": "Validation failed",
                "error": "Request body must be a list of furniture objects"
            }, 400

        errors = []
       

        for index, furniture in enumerate(Bulk_data):

            # Validate each furniture object
            error = validate_furniture(furniture)

            if error:
                errors.append({
                    "index": index,
                    "error": error,
                    
                })
                continue
            try:
                logger.info("Ingest furniture bulk successfully")
                deps.crud.create_furniture(
                        name=furniture["name"],
                        category=furniture["category"],
                        width=furniture["width"],
                        height=furniture["height"],
                        depth=furniture["depth"],
                        material=furniture["material"],
                        price=furniture["price"],
                        style=furniture["style"],
                        product_image=furniture["product_image"]
                    )
            except Exception as e:
                logger.error("Error occurred while ingesting furniture in bulk: %s", e)

        return {
            "message": "Bulk ingestion completed",
            "errors": errors
        }, 201
except Exception as e:
    logger.error("Error occurred while defining ingestFurnitureBulk route: %s", e)


