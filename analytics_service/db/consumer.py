import json
import logging
from kafka import KafkaConsumer
from analytics_service.db.writer import TimescaleWriter

logger = logging.getLogger(__name__)


def run(kafka_servers: str, topic: str, db_url: str) -> None:
    writer = TimescaleWriter(db_url)
    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=kafka_servers,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        auto_offset_reset="earliest",
        group_id="analytics-consumer",
    )
    logger.info("Analytics consumer listening on topic: %s", topic)
    for msg in consumer:
        try:
            writer.write(msg.value)
        except Exception as e:
            logger.error("Failed to write event: %s", e)
