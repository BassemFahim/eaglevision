import logging
import os
from dotenv import load_dotenv
from analytics_service.db.consumer import run

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

if __name__ == "__main__":
    run(
        kafka_servers=os.getenv("KAFKA_SERVERS", "localhost:9092"),
        topic=os.getenv("KAFKA_TOPIC", "equipment-events"),
        db_url=os.getenv("DB_URL"),
    )
