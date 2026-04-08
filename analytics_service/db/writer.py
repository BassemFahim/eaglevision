import logging
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from analytics_service.db.models import Base, EquipmentEvent

logger = logging.getLogger(__name__)


class TimescaleWriter:
    def __init__(self, db_url: str):
        self.engine = create_engine(db_url, pool_pre_ping=True)
        Base.metadata.create_all(self.engine)
        self._Session = sessionmaker(bind=self.engine)
        logger.info("TimescaleDB connected and schema ready.")

    def write(self, payload: dict) -> None:
        with self._Session() as session:
            row = EquipmentEvent(
                frame_id        = payload["frame_id"],
                equipment_id    = payload["equipment_id"],
                equipment_class = payload["equipment_class"],
                state           = payload["utilization"]["current_state"],
                activity        = payload["utilization"]["current_activity"],
                motion_source   = payload["utilization"]["motion_source"],
                active_seconds  = payload["time_analytics"]["total_active_seconds"],
                idle_seconds    = payload["time_analytics"]["total_idle_seconds"],
                utilization_pct = payload["time_analytics"]["utilization_percent"],
            )
            session.add(row)
            session.commit()
