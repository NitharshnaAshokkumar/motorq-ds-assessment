import matplotlib.pyplot as plt
import plotly.express as px

def plot_missingness(df, title):
    miss = df.isna().mean().sort_values(ascending=False).head(20) * 100
    plt.figure(figsize=(10, 4))
    plt.bar(miss.index.astype(str), miss.values)
    plt.xticks(rotation=75)
    plt.title(title)
    plt.ylabel("Missing %")
    plt.tight_layout()
    plt.show()

def plot_battery_timeseries(df, vehicle_id):
    sample = df[df["vehicle_id"] == vehicle_id]
    fig = px.line(sample, x="ts", y="battery_pct",
                  title=f"Battery % over time ({vehicle_id})")
    fig.show()

def plot_charging_scatter(events):
    fig = px.scatter(
        events,
        x="duration_min",
        y="rise_pct",
        hover_data=["vehicle_id"],
        title="Charging Event Quality Check"
    )
    fig.show()

def plot_ignition_event_counts(ignition_events):
    counts = ignition_events["event_type"].value_counts()

    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar")
    plt.xlabel("Ignition Event Type")
    plt.ylabel("Count")
    plt.title("Count of Ignition ON vs OFF Events")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

def plot_ignition_events_per_vehicle(ignition_events, top_n=10):
    counts = ignition_events.groupby("vehicle_id").size() \
                             .sort_values(ascending=False) \
                             .head(top_n)

    plt.figure(figsize=(10, 4))
    counts.plot(kind="bar")
    plt.xlabel("Vehicle ID")
    plt.ylabel("Number of Ignition Events")
    plt.title(f"Top {top_n} Vehicles by Ignition Events")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()
