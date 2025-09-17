import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d import Axes3D


###############################

def plot_kMeans_RGB(X, centroids, idx, K):
    # Plot the colors and centroids in a 3D space
    fig = plt.figure(figsize=(16, 16))
    ax = fig.add_subplot(221, projection='3d')
    ax.scatter(*X.T*255, zdir='z', depthshade=False, s=.3, c=X)
    ax.scatter(*centroids.T*255, zdir='z', depthshade=False, s=500, c='red', marker='x', lw=3)
    
    ax.set_xlabel('R value - Redness')
    ax.set_ylabel('G value - Greenness')
    ax.set_zlabel('B value - Blueness')
    
    ax.yaxis.set_pane_color((0., 0., 0., .2))
    ax.set_title("Original colors and their color clusters' centroids")
    plt.show()

def show_centroid_colors(centroids):
    palette = np.expand_dims(centroids, axis=0)
    num = np.arange(0,len(centroids))
    plt.figure(figsize=(16, 16))
    plt.xticks(num)
    plt.yticks([])
    plt.imshow(palette)


def plot_progress_kMeans(X, centroids, previous_centroids, idx, K, i):
    # Plot the examples
    plot_data_points(X, idx)
    
    # Plot the centroids as black 'x's
    plt.scatter(centroids[:, 0], centroids[:, 1], marker='x', c='k', linewidths=3)
    
    # Plot history of the centroids with lines
    for j in range(centroids.shape[0]):
        draw_line(centroids[j, :], previous_centroids[j, :])
    
    plt.title("Iteration number %d" %i)

def plot_data_points(X, idx):
    # Define colormap to match Figure 1 in the notebook
    cmap = ListedColormap(["red", "green", "blue"])
    c = cmap(idx)
    
    # plots data points in X, coloring them so that those with the same
    # index assignments in idx have the same color
    plt.scatter(X[:, 0], X[:, 1], facecolors='none', edgecolors=c, linewidth=0.1, alpha=0.7)

def draw_line(p1, p2, style="-k", linewidth=1):
    plt.plot([p1[0], p2[0]], [p1[1], p2[1]], style, linewidth=linewidth)


###############################
def find_closest_centroids(X, centroids):
    #set K
    K = centroids.shape[0]
    idx = np.zeros(X.shape[0], dtype=int)

    for i in range(X.shape[0]):
        distance = []
        for j in range(centroids.shape[0]):
            #to calculate the distance between x[i] and centroids
            norm_ij = np.linalg.norm(X[i]-centroids[j])
            distance.append(norm_ij)
        #to find min distance
        idx[i] = np.argmin(distance)


    return idx



def compute_centroids(X, idx, K):
    
    m, n = X.shape
    centroids = np.zeros((K, n))
    
    for k in range(K):   
        #X[i] assigned to centroids k
        points = X[idx == k]
        #mean of the points that assigned / to find new places of centroids
        centroids[k] = np.mean(points, axis = 0)
    
    return centroids


def run_kMeans(X, initial_centroids, max_iters=10, plot_progress=False):

    m,n = X.shape
    K = initial_centroids.shape[0]
    centroids = initial_centroids
    previous_centroids = centroids    
    idx = np.zeros(m)
    plt.figure(figsize=(8, 6))

    #k-means alogrithm
    for i in range(max_iters):
        
        print("K-Means iteration %d/%d" % (i, max_iters-1))
        #each X, assign it to the closest centroid
        idx = find_closest_centroids(X, centroids)
        
        if plot_progress:
            plot_progress_kMeans(X, centroids, previous_centroids, idx, K, i)
            previous_centroids = centroids
        #compute new centroids
        centroids = compute_centroids(X, idx, K)
    plt.show() 
    
    return centroids, idx


def kMeans_init_centroids(X, K): 
    #randomly reorder the examples
    randidx = np.random.permutation(X.shape[0])
    #take the first K examples as centroids
    centroids = X[randidx[:K]]
    
    return centroids



#####image compression with k-means#####

original_img = plt.imread('dog.png')
plt.imshow(original_img)
print("Shape of original_img is:", original_img.shape)
#img: 381(height),271(width),rgb(3)
#reshape => 381 x 271 = 103.251
#0-255 arranges to 0-1
X_img = np.reshape(original_img, (original_img.shape[0] * original_img.shape[1], 3))

#16 clusters
K = 16
max_iters = 10

initial_centroids = kMeans_init_centroids(X_img, K)

#run k-means
centroids, idx = run_kMeans(X_img, initial_centroids, max_iters)

print("Shape of idx:", idx.shape)
print("Closest centroid for the first five elements:", idx[:5])

#plot the colors of image and mark the centroids on 3d surface
plot_kMeans_RGB(X_img, centroids, idx, K)
#the selected 16 colors
show_centroid_colors(centroids)


#find the closest centroid of each pixel
idx = find_closest_centroids(X_img, centroids)
#replace each pixel with the color of the closest centroid
X_recovered = centroids[idx, :] 
#reshape image into proper dimensions
X_recovered = np.reshape(X_recovered, original_img.shape)


#original image
fig, ax = plt.subplots(1,2, figsize=(16,16))
plt.axis('off')

ax[0].imshow(original_img)
ax[0].set_title('Original')
ax[0].set_axis_off()


#compressed image
ax[1].imshow(X_recovered)
ax[1].set_title('Compressed with %d colours'%K)
ax[1].set_axis_off()

plt.tight_layout()
plt.show()