"""
EagleVision Streamlit Dashboard
Consumes Kafka events in real-time and displays:
  - Live machine status (ACTIVE / INACTIVE)
  - Current activity label
  - Running utilization counters per machine
"""
import json
import os
import streamlit as st
from kafka import KafkaConsumer
from ui_service.components.stats_panel import render

KAFKA_SERVERS = os.getenv("KAFKA_SERVERS", "localhost:9092")
KAFKA_TOPIC   = os.getenv("KAFKA_TOPIC", "equipment-events")

st.set_page_config(
    page_title="EagleVision — Equipment Dashboard",
    page_icon="🦅",
    layout="wide",
)
st.title("EagleVision — Equipment Utilization Dashboard")

if "machines" not in st.session_state:
    st.session_state.machines = {}

col_status, col_metrics = st.columns([1, 2])

with col_status:
    st.subheader("Live Machine Status")
    status_slot = st.empty()

with col_metrics:
    st.subheader("Utilization Metrics")
    metrics_slot = st.empty()

@st.cache_resource
def get_consumer():
    return KafkaConsumer(
        KAFKA_TOPIC,
        bootstrap_servers=KAFKA_SERVERS,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        auto_offset_reset="latest",
        consumer_timeout_ms=500,
        group_id="ui-consumer",
    )

consumer = get_consumer()

for msg in consumer:
    event  = msg.value
    eq_id  = event["equipment_id"]
    ta     = event["time_analytics"]
    util   = event["utilization"]

    st.session_state.machines[eq_id] = {
        "class":           event["equipment_class"],
        "state":           util["current_state"],
        "activity":        util["current_activity"],
        "motion_source":   util["motion_source"],
        "active_seconds":  ta["total_active_seconds"],
        "idle_seconds":    ta["total_idle_seconds"],
        "utilization_pct": ta["utilization_percent"],
    }

    with status_slot:
        for mid, m in st.session_state.machines.items():
            icon = "🟢" if m["state"] == "ACTIVE" else "🔴"
            st.markdown(f"{icon} **{mid}** ({m['class']}) — `{m['activity']}`")

    with metrics_slot:
        render(st.session_state.machines)
