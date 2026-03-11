import numpy as np
from sklearn.cluster import KMeans

# Sensor data (Temperature, Pressure)
data = np.array([
    [25, 101],
    [26, 100],
    [24, 102],
    [35, 110],
    [36, 111],
    [34, 109]
])

# Create K-Means model with 2 clusters
kmeans = KMeans(n_clusters=2)

# Train the model
kmeans.fit(data)

# Get cluster labels
labels = kmeans.labels_

print("Cluster Labels:")
print(labels)

# Get cluster centers
print("\nCluster Centers:")
print(kmeans.cluster_centers_)
