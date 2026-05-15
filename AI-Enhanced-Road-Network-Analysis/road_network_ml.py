import os
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

os.makedirs("outputs", exist_ok=True)

roads = pd.DataFrame({
    "start": ["Delhi", "Delhi", "Noida", "Noida", "Gurugram", "Gurugram", "Faridabad", "Ghaziabad", "Meerut", "Rohtak"],
    "end":   ["Noida", "Gurugram", "Faridabad", "Ghaziabad", "Faridabad", "Meerut", "Rohtak", "Meerut", "Rohtak", "Panipat"],
    "distance_km": [18, 32, 20, 15, 25, 55, 35, 40, 50, 60],
    "traffic_level": [4, 5, 3, 2, 4, 5, 3, 2, 4, 5],
    "road_type": [1, 2, 1, 1, 2, 3, 2, 1, 2, 3]
})

roads["travel_time_min"] = (
    roads["distance_km"] * 2
    + roads["traffic_level"] * 5
    + roads["road_type"] * 3
)

X = roads[["distance_km", "traffic_level", "road_type"]]
y = roads["travel_time_min"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

roads["predicted_time_min"] = model.predict(X)

G = nx.Graph()

for _, row in roads.iterrows():
    G.add_edge(
        row["start"],
        row["end"],
        weight=row["predicted_time_min"],
        distance=row["distance_km"]
    )

shortest_path = nx.shortest_path(
    G,
    source="Delhi",
    target="Panipat",
    weight="weight"
)

shortest_time = nx.shortest_path_length(
    G,
    source="Delhi",
    target="Panipat",
    weight="weight"
)

pos = nx.spring_layout(G, seed=42)

plt.figure(figsize=(10, 7))
nx.draw(
    G,
    pos,
    with_labels=True,
    node_size=3000,
    font_size=10
)

edge_labels = nx.get_edge_attributes(G, "distance")

nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels=edge_labels
)

plt.title("Road Network Graph")
plt.savefig(
    "outputs/road_network.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

plt.figure(figsize=(10, 7))

nx.draw(
    G,
    pos,
    with_labels=True,
    node_size=3000,
    font_size=10
)

path_edges = list(zip(shortest_path, shortest_path[1:]))

nx.draw_networkx_edges(
    G,
    pos,
    edgelist=path_edges,
    width=5
)

nx.draw_networkx_nodes(
    G,
    pos,
    nodelist=shortest_path,
    node_size=3500
)

plt.title(
    f"AI-Based Shortest Path: {' → '.join(shortest_path)}"
)

plt.savefig(
    "outputs/shortest_path.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

roads.to_csv(
    "outputs/ml_prediction_results.csv",
    index=False
)

print("Project completed successfully.")
print("Shortest Path:", " → ".join(shortest_path))
print("Predicted Travel Time:", round(shortest_time, 2), "minutes")
print("ML Model MAE:", round(mae, 2))
print("Outputs saved in outputs folder.")
