from sqlalchemy import Column, String, Float, Integer, DateTime
from sqlalchemy.orm import DeclarativeBase
from datetime import datetime


class Base(DeclarativeBase):
    pass


class EquipmentEvent(Base):
    __tablename__ = "equipment_events"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    recorded_at     = Column(DateTime, default=datetime.utcnow, index=True)
    frame_id        = Column(Integer)
    equipment_id    = Column(String(32), index=True)
    equipment_class = Column(String(32))
    state           = Column(String(16))
    activity        = Column(String(32))
    motion_source   = Column(String(32))
    active_seconds  = Column(Float)
    idle_seconds    = Column(Float)
    utilization_pct = Column(Float)
