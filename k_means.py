import pandas as pd 
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt

#create dataset 
from sklearn.datasets import make_blobs
X,y=make_blobs(n_samples=300,centers=4,cluster_std=1.8,random_state=101)

#see the dataset before clustering
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(X[:, 0], X[:, 1], s=50) 
plt.title("dataset)") 
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

#use kmeans
from sklearn.cluster import KMeans
kmeans=KMeans(n_clusters=3)
kmeans.fit(X)
y_kmeans=kmeans.predict(X)
centers=kmeans.cluster_centers_

# see the dataset after KMeans
plt.subplot(1, 2, 2) # 2nd plot 
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis')
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, marker='x')
plt.title("After K-Means (3 Clusters)") 
plt.xlabel("Feature 1") 
plt.ylabel("Feature 2") 
plt.tight_layout() 
plt.show()