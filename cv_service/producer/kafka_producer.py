import json
import logging
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
import time

logger = logging.getLogger(__name__)


class EquipmentEventProducer:
    """
    Publishes per-frame equipment state events to a Kafka topic.
    Retries connection up to max_retries times on startup.
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "equipment-events",
        max_retries: int = 10,
    ):
        self.topic = topic
        self.producer = self._connect(bootstrap_servers, max_retries)

    def _connect(self, servers: str, retries: int) -> KafkaProducer:
        for attempt in range(1, retries + 1):
            try:
                producer = KafkaProducer(
                    bootstrap_servers=servers,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                    acks="all",
                    retries=3,
                )
                logger.info("Kafka producer connected on attempt %d", attempt)
                return producer
            except NoBrokersAvailable:
                logger.warning("Kafka not ready, retry %d/%d …", attempt, retries)
                time.sleep(3)
        raise RuntimeError("Could not connect to Kafka after %d attempts" % retries)

    def send(self, payload: dict) -> None:
        self.producer.send(self.topic, value=payload)

    def flush(self) -> None:
        self.producer.flush()

    @staticmethod
    def build_payload(
        frame_id: int,
        equipment_id: str,
        equipment_class: str,
        state: str,
        activity: str,
        motion_source: str,
        tracker,           # MachineTimeTracker instance
    ) -> dict:
        total = tracker.total_seconds
        h = int(total // 3600)
        m = int((total % 3600) // 60)
        s = int(total % 60)
        ms = int((total % 1) * 1000)
        return {
            "frame_id": frame_id,
            "equipment_id": equipment_id,
            "equipment_class": equipment_class,
            "timestamp": f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}",
            "utilization": {
                "current_state": state,
                "current_activity": activity,
                "motion_source": motion_source,
            },
            "time_analytics": {
                "total_tracked_seconds": tracker.total_seconds,
                "total_active_seconds": tracker.active_seconds,
                "total_idle_seconds": tracker.idle_seconds,
                "utilization_percent": tracker.utilization_percent,
            },
        }
