# Project 2 - Xavier Wattermann - CEG6500
import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from astropy.cosmology import Planck18
from dash import Input, Output, dcc, html
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN

# Seed Data -> TODO: replace this real data
np.random.seed(42)
n_samples = 1200

ra = np.random.normal(53.1625, 0.025, n_samples)
dec = np.random.normal(-27.7914, 0.025, n_samples)
z = np.random.gamma(shape=2.0, scale=0.8, size=n_samples) + 0.1
mag = np.random.uniform(22.0, 29.0, n_samples)

df = pd.DataFrame(
    {
        "id": [f"HUDF-{i:04d}" for i in range(n_samples)],
        "ra": ra,
        "dec": dec,
        "z": z,
        "mag": mag,
    }
)
