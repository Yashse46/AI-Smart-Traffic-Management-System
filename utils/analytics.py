"""Hourly / daily analytics, Plotly charts and downloadable reports."""
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config

FREQ = {"Minute": "min", "Hour": "h", "Day": "D"}
TYPES = list(config.VEHICLE_CLASSES.values())
LEVEL_ORDER = ["LOW", "MEDIUM", "HIGH"]
LEVEL_COLORS = {"LOW": "#2ca02c", "MEDIUM": "#ff9f1c", "HIGH": "#d62728"}
PLURALS = {"Car": "Cars", "Bike": "Bikes", "Bus": "Buses", "Truck": "Trucks"}
TYPE_COLORS = {"Car": "#2ca02c", "Bike": "#ff9f1c", "Bus": "#1f77b4", "Truck": "#9467bd"}


# ------------------------------------------------------------------ tables
def counts_by_period(events, granularity="Hour"):
    cols = ["period"] + TYPES + ["Total"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols)
    df = events.copy()
    freq = FREQ[granularity]
    df["period"] = df["logged_at"].dt.floor(freq)
    t = df.groupby(["period", "vehicle_type"]).size().unstack(fill_value=0)
    t = t.reindex(columns=TYPES, fill_value=0)
    t = t.reindex(pd.date_range(t.index.min(), t.index.max(), freq=freq), fill_value=0)
    t.index.name = "period"
    t["Total"] = t.sum(axis=1)
    return t.reset_index()


def build_summary(events, log, wrong):
    ev = events if events is not None else pd.DataFrame()
    lg = log if log is not None else pd.DataFrame()
    s = {"Total vehicles": int(len(ev))}
    for t in TYPES:
        s[PLURALS[t]] = int((ev["vehicle_type"] == t).sum()) if not ev.empty else 0
    if not ev.empty:
        hourly = ev["logged_at"].dt.floor("h").value_counts()
        s["Peak hour"] = f"{hourly.idxmax():%Y-%m-%d %H:%M} ({int(hourly.max())} vehicles)"
    else:
        s["Peak hour"] = "-"
    if not lg.empty:
        share = lg["congestion_level"].value_counts(normalize=True) * 100
        for lvl in LEVEL_ORDER:
            s[f"Time at {lvl} congestion"] = f"{share.get(lvl, 0.0):.1f}%"
        s["Max vehicles in zone"] = int(lg["vehicles_in_zone"].max())
        s["Avg vehicles in zone"] = round(float(lg["vehicles_in_zone"].mean()), 1)
    s["Wrong-way events"] = int(len(wrong)) if wrong is not None else 0
    return s


# ------------------------------------------------------------------ figures
def _empty_fig(message):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=16))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=300)
    return fig


def fig_counts_by_period(table, granularity):
    if table.empty:
        return _empty_fig("No vehicle crossings recorded yet")
    long = table.melt(id_vars="period", value_vars=TYPES, var_name="Vehicle", value_name="Count")
    fig = px.bar(long, x="period", y="Count", color="Vehicle", color_discrete_map=TYPE_COLORS,
                 barmode="stack", title=f"Vehicles per {granularity.lower()}")
    fig.update_layout(xaxis_title=None, legend_title=None)
    return fig


def fig_density_timeline(log):
    if log is None or log.empty:
        return _empty_fig("No density data yet")
    d = log if len(log) <= 5000 else log.iloc[:: len(log) // 5000 + 1]
    fig = px.scatter(d, x="logged_at", y="vehicles_in_zone", color="congestion_level",
                     color_discrete_map=LEVEL_COLORS, category_orders={"congestion_level": LEVEL_ORDER},
                     title="Traffic density (vehicles in monitored zone)")
    fig.add_trace(go.Scatter(x=d["logged_at"], y=d["vehicles_in_zone"], mode="lines",
                             line=dict(color="rgba(120,120,120,.4)", width=1), showlegend=False))
    fig.update_layout(xaxis_title=None, yaxis_title="Vehicles", legend_title="Congestion")
    return fig


def fig_speed(log):
    if log is None or log.empty:
        return _empty_fig("No speed data yet")
    d = log if len(log) <= 5000 else log.iloc[:: len(log) // 5000 + 1]
    fig = px.line(d, x="logged_at", y="avg_speed", title="Average speed in zone (frame-heights / second)")
    fig.update_layout(xaxis_title=None, yaxis_title=None)
    return fig


def fig_congestion_share(log):
    if log is None or log.empty:
        return _empty_fig("No congestion data yet")
    c = log["congestion_level"].value_counts().reindex(LEVEL_ORDER).dropna().reset_index()
    c.columns = ["Level", "Samples"]
    fig = px.pie(c, names="Level", values="Samples", hole=0.5, color="Level",
                 color_discrete_map=LEVEL_COLORS, title="Time spent in each congestion level")
    return fig


def fig_vehicle_mix(events):
    if events is None or events.empty:
        return _empty_fig("No vehicles counted yet")
    c = events["vehicle_type"].value_counts().reset_index()
    c.columns = ["Vehicle", "Count"]
    return px.pie(c, names="Vehicle", values="Count", color="Vehicle",
                  color_discrete_map=TYPE_COLORS, title="Vehicle mix")


# ------------------------------------------------------------------ reports
def build_html_report(title, summary, figs, tables):
    rows = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in summary.items())
    parts = [f"<h1>{title}</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M}</p>",
             f"<h2>Summary</h2><table class='sum'>{rows}</table>"]
    for i, fig in enumerate(figs):
        parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    for name, df in tables.items():
        parts.append(f"<h2>{name}</h2>" + df.to_html(index=False, border=0))
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:30px auto;padding:0 16px}"
           "table{border-collapse:collapse}td,th{padding:6px 12px;border-bottom:1px solid #ddd;text-align:left}"
           ".sum th{width:260px}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"


def save_report(html, period_table, events):
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    paths = {
        "html": config.REPORT_DIR / f"traffic_report_{stamp}.html",
        "csv_periods": config.REPORT_DIR / f"traffic_by_period_{stamp}.csv",
        "csv_events": config.REPORT_DIR / f"vehicle_events_{stamp}.csv",
    }
    paths["html"].write_text(html, encoding="utf-8")
    period_table.to_csv(paths["csv_periods"], index=False)
    events.to_csv(paths["csv_events"], index=False)
    return paths
