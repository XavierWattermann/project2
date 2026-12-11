import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull
import open3d as o3d

# 1. Load data (sample columns: 'ra', 'dec', 'z')
# Replace with: df = pd.read_csv("galaxy_catalog.csv")
np.random.seed(42)
n_samples = 2500
ra = np.random.uniform(150.0, 160.0, n_samples)
dec = np.random.uniform(10.0, 20.0, n_samples)
z = np.random.uniform(0.02, 0.12, n_samples)

# 2. Coordinate Transformation (Spherical to Cartesian Mpc)
cosmo = Planck18
distances = cosmo.comoving_distance(z).value  # Distance in Mpc

ra_rad = np.radians(ra)
dec_rad = np.radians(dec)

x = distances * np.cos(dec_rad) * np.cos(ra_rad)
y = distances * np.cos(dec_rad) * np.sin(ra_rad)
z_coord = distances * np.sin(dec_rad)
points = np.column_stack((x, y, z_coord))

# Center the point cloud for smooth camera rotation
center = np.mean(points, axis=0)
centered_points = points - center

# 3. Spatial Clustering via DBSCAN
# eps tuned to cosmic scale in Mpc (e.g., 8-15 Mpc typical cluster threshold)
clustering = DBSCAN(eps=12.0, min_samples=6).fit(centered_points)
labels = clustering.labels_

# 4. Construct Open3D Visualization Objects
geometries = []

# Galaxy Point Cloud
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(centered_points)

# Assign colors: Gray for background/noise, unique colors for clusters
unique_labels = set(labels)
colors = np.full((len(points), 3), [0.35, 0.35, 0.35])  # default muted gray

for label in unique_labels:
    if label == -1:
        continue
    mask = (labels == label)
    cluster_pts = centered_points[mask]
    
    # Random vibrant RGB for each cluster
    cluster_color = np.random.uniform(0.4, 1.0, 3)
    colors[mask] = cluster_color
    
    # 5. Generate 3D Convex Hull mesh around cluster if enough members
    if len(cluster_pts) >= 4:
        try:
            hull = ConvexHull(cluster_pts)
            hull_mesh = o3d.geometry.TriangleMesh()
            hull_mesh.vertices = o3d.utility.Vector3dVector(cluster_pts)
            hull_mesh.triangles = o3d.utility.Vector3iVector(hull.simplices)
            
            # Create wireframe for clear rendering inside point cloud
            wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(hull_mesh)
            wireframe.paint_uniform_color(cluster_color)
            geometries.append(wireframe)
        except Exception:
            pass

pcd.colors = o3d.utility.Vector3dVector(colors)
geometries.append(pcd)

# 6. Run Interactive Open3D Visualizer
vis = o3d.visualization.Visualizer()
vis.create_window(window_name="Cosmic Web & Cluster Visualizer", width=1280, height=720)
for geom in geometries:
    vis.add_geometry(geom)

render_opt = vis.get_render_option()
render_opt.background_color = np.array([0.05, 0.05, 0.07])
render_opt.point_size = 3.5

vis.run()
vis.destroy_window()
