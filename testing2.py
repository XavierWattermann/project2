import numpy as np
from astropy.cosmology import Planck18
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull
import plotly.graph_objects as go

# 1. Generate sample data
np.random.seed(42)
n_samples = 2500
ra = np.random.uniform(150.0, 160.0, n_samples)
dec = np.random.uniform(10.0, 20.0, n_samples)
z = np.random.uniform(0.02, 0.12, n_samples)

# 2. Coordinate Transformation (Spherical to Cartesian Mpc)
distances = Planck18.comoving_distance(z).value
ra_rad, dec_rad = np.radians(ra), np.radians(dec)

x = distances * np.cos(dec_rad) * np.cos(ra_rad)
y = distances * np.cos(dec_rad) * np.sin(ra_rad)
z_coord = distances * np.sin(dec_rad)
points = np.column_stack((x, y, z_coord))
centered_points = points - np.mean(points, axis=0)

# 3. Spatial Clustering via DBSCAN
labels = DBSCAN(eps=12.0, min_samples=6).fit_predict(centered_points)

fig = go.Figure()

# Plot unclustered background galaxies
noise_mask = (labels == -1)
fig.add_trace(go.Scatter3d(
    x=centered_points[noise_mask, 0],
    y=centered_points[noise_mask, 1],
    z=centered_points[noise_mask, 2],
    mode='markers',
    marker=dict(size=2, color='rgba(120, 120, 130, 0.4)'),
    name='Field Galaxies'
))

# Plot clusters and translucent 3D Convex Hulls
for label in set(labels):
    if label == -1:
        continue
    cluster_pts = centered_points[labels == label]
    color_rgb = f"rgb({np.random.randint(80,255)}, {np.random.randint(80,255)}, {np.random.randint(80,255)})"
    
    fig.add_trace(go.Scatter3d(
        x=cluster_pts[:, 0], y=cluster_pts[:, 1], z=cluster_pts[:, 2],
        mode='markers',
        marker=dict(size=3.5, color=color_rgb),
        name=f'Cluster {label}'
    ))
    
    if len(cluster_pts) >= 4:
        hull = ConvexHull(cluster_pts)
        fig.add_trace(go.Mesh3d(
            x=cluster_pts[:, 0], y=cluster_pts[:, 1], z=cluster_pts[:, 2],
            i=hull.simplices[:, 0], j=hull.simplices[:, 1], k=hull.simplices[:, 2],
            color=color_rgb,
            opacity=0.2,
            showlegend=False
        ))

fig.update_layout(
    template="plotly_dark",
    title="Cosmic Web & Cluster Visualizer",
    scene=dict(xaxis_title="X (Mpc)", yaxis_title="Y (Mpc)", zaxis_title="Z (Mpc)")
)

#fig.show()
fig.write_html("cosmic_web_demo.html")
