import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs

X, y_true = make_blobs(n_samples=50, centers=4, cluster_std=0.8, random_state=42)


linked = linkage(X, method='ward')

plt.figure(figsize=(12, 7))
dendrogram(linked,
           orientation='top',
           labels=y_true,  
           distance_sort='descending',
           show_leaf_counts=True)
plt.title('Agglomerative Clustering Dendrogram (Ward Linkage)')
plt.ylabel('Ward distance (cluster dissimilarity)')
plt.xlabel('Data Points (labeled by true cluster)')
plt.show()


agg_cluster = AgglomerativeClustering(n_clusters=4, linkage='ward')


cluster_labels = agg_cluster.fit_predict(X)

print("Cluster labels assigned to each point:")
print(cluster_labels)


plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], X[:, 1], c=cluster_labels, cmap='viridis', s=50)
plt.title('Final Clusters (n_clusters=4)')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()