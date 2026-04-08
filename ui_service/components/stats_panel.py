import streamlit as st


def render(machines: dict) -> None:
    """Renders the utilization stats table."""
    if not machines:
        st.info("Waiting for equipment data…")
        return

    for eq_id, m in machines.items():
        state_color = "green" if m["state"] == "ACTIVE" else "red"
        st.markdown(
            f"**{eq_id}** — :{state_color}[{m['state']}] &nbsp; `{m['activity']}`"
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Working", f"{m['active_seconds']:.0f}s")
        c2.metric("Idle",    f"{m['idle_seconds']:.0f}s")
        c3.metric("Utilization", f"{m['utilization_pct']:.1f}%")
        st.divider()
