import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from astropy.cosmology import Planck18
from dash import Input, Output, State, ctx, dcc, html
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN

# 1. Load & Clean Real NASA/STScI UVUDF Catalog
raw_df = pd.read_csv("hudf_catalog.csv")
df = raw_df[raw_df["STAR"] == 0].copy()

df["z"] = np.where(df["SPECZ"] > 0, df["SPECZ"], df["Z_BPZ"])
df["z_type"] = np.where(df["SPECZ"] > 0, "Spectroscopic (SPECZ)", "Photometric (Z_BPZ)")
df = df[(df["z"] > 0.05) & (df["z"] <= 7.0)].copy()

df["mag"] = np.where(
    (df["MAG_F775W"] > 15) & (df["MAG_F775W"] < 35), df["MAG_F775W"], 27.5
)
df = df.nsmallest(2500, "mag").reset_index(drop=True)

# 2. Cosmological Calculations (Planck 2018)
df["dist_mpc"] = Planck18.comoving_distance(df["z"].values).value
df["lookback_gyr"] = Planck18.lookback_time(df["z"].values).value
df["universe_age_gyr"] = Planck18.age(df["z"].values).value

# 3. Visual Tunnel Coordinate Mapping (Spreads the narrow pencil-beam into a navigable 3D corridor)
# Normalize RA and Dec around the field center (-1 to +1 range)
ra_center, dec_center = df["RA"].median(), df["DEC"].median()
ra_norm = (df["RA"] - ra_center) / (df["RA"].max() - df["RA"].min()) * 2.0
dec_norm = (df["DEC"] - dec_center) / (df["DEC"].max() - df["DEC"].min()) * 2.0

# Expand sky plane into a 3D perspective cone so foreground and background spread cleanly
cone_spread = 350.0 + (df["z"] * 85.0)
df["vx"] = ra_norm * cone_spread
df["vy"] = dec_norm * cone_spread
df["vz"] = df["z"] * 300.0  # Lookback tunnel axis

# 4. Spatial Clustering in Visual Tunnel Space
cluster_pts_input = df[["vx", "vy", "vz"]].values
df["cluster"] = DBSCAN(eps=85.0, min_samples=10).fit_predict(cluster_pts_input)

# 5. Curate 6 Storytelling Landmarks across Cosmic History
landmarks = []
story_tiers = [
    (
        "Chapter 1: The Nearby Universe (z ≈ 0.2)",
        0.1,
        0.35,
        "Close to home (~2.5 billion years ago), galaxies have had billions of years to merge and settle into grand, structured spiral disks and smooth ellipticals.",
    ),
    (
        "Chapter 2: Cosmic Noon Peak (z ≈ 1.0)",
        0.85,
        1.15,
        "Roughly 7.8 billion years ago—before our Sun was even born—star formation across the universe hit its all-time peak. Galaxies here glow intensely in ultraviolet and blue light.",
    ),
    (
        "Chapter 3: The Redshift Wall (z ≈ 1.8)",
        1.65,
        1.95,
        "Notice the dense cluster of galaxies here. Gravity pulls galaxies into massive filaments and walls separated by vast cosmic voids.",
    ),
    (
        "Chapter 4: Turbulent Proto-Disks (z ≈ 3.0)",
        2.8,
        3.3,
        "Looking back 11.5 billion years, spiral structure largely disappears. Galaxies are clumpy, chaotic, and actively colliding.",
    ),
    (
        "Chapter 5: Epoch of Reionization (z ≈ 4.5)",
        4.2,
        4.9,
        "Over 12.3 billion years in the past, ultraviolet radiation from these young starburst galaxies was clearing away the primordial hydrogen fog.",
    ),
    (
        "Chapter 6: Dawn of Galaxies (z > 5.5)",
        5.5,
        7.0,
        "Near the edge of Hubble's vision: tiny, heavily redshifted infant galaxies seen less than 1 billion years after the Big Bang.",
    ),
]

for title, z_min, z_max, narrative in story_tiers:
    subset = df[(df["z"] >= z_min) & (df["z"] <= z_max)]
    if not subset.empty:
        # Pick the brightest, highest-confidence galaxy in that era
        best = subset.sort_values(by=["SPECZ", "mag"], ascending=[False, True]).iloc[0]
        landmarks.append(
            {
                "title": title,
                "narrative": narrative,
                "row_idx": int(best.name),
                "id": int(best["ID"]),
            }
        )


# Helper: Compute Spectral Energy Distribution (SED) bar values from real Hubble fluxes
def get_hubble_bands(row):
    bands = [
        ("UV (F336W)", row.get("FLUX_F336W", -99)),
        ("Blue (F435W)", row.get("FLUX_F435W", -99)),
        ("Green (F606W)", row.get("FLUX_F606W", -99)),
        ("Red (F775W)", row.get("FLUX_F775W", -99)),
        ("Near-IR (F125W)", row.get("FLUX_F125W", -99)),
        ("IR (F160W)", row.get("FLUX_F160W", -99)),
    ]
    valid = [(name, max(val, 0.0)) for name, val in bands if val > -50]
    if not valid:
        return []
    max_flux = max(v for _, v in valid) or 1.0
    return [(name, val, (val / max_flux) * 100.0) for name, val in valid]


# 6. Build Dash Application
app = dash.Dash(__name__)

app.layout = html.Div(
    style={
        "backgroundColor": "#090b10",
        "color": "#e5e7eb",
        "fontFamily": "system-ui, -apple-system, sans-serif",
        "height": "100vh",
        "display": "flex",
        "flexDirection": "column",
    },
    children=[
        dcc.Store(
            id="selected-galaxy-idx", data=landmarks[0]["row_idx"] if landmarks else 0
        ),
        dcc.Store(id="landmark-step", data=0),
        # Top Storytelling & Navigation Bar
        html.Div(
            style={
                "padding": "12px 24px",
                "borderBottom": "1px solid #1f2937",
                "backgroundColor": "#0f131a",
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "gap": "20px",
            },
            children=[
                html.Div(
                    [
                        html.H2(
                            "CosmoWeb3D: Journey Through the Hubble Ultra Deep Field",
                            style={"margin": 0, "fontSize": "18px", "color": "#f9fafb"},
                        ),
                        html.Div(
                            "Explore 13 billion years of cosmic history • Click any galaxy or step through chapters",
                            style={"fontSize": "12px", "color": "#9ca3af"},
                        ),
                    ]
                ),
                # Guided Tour Controls
                html.Div(
                    style={"display": "flex", "alignItems": "center", "gap": "10px"},
                    children=[
                        html.Button(
                            "◀ Prev Era",
                            id="btn-prev",
                            n_clicks=0,
                            style={
                                "padding": "7px 14px",
                                "backgroundColor": "#1f2937",
                                "color": "#f3f4f6",
                                "border": "1px solid #374151",
                                "borderRadius": "6px",
                                "cursor": "pointer",
                            },
                        ),
                        dcc.Dropdown(
                            id="chapter-dropdown",
                            options=[
                                {"label": lm["title"], "value": i}
                                for i, lm in enumerate(landmarks)
                            ],
                            value=0,
                            clearable=False,
                            style={
                                "width": "290px",
                                "color": "#111827",
                                "fontSize": "13px",
                            },
                        ),
                        html.Button(
                            "Next Era ▶",
                            id="btn-next",
                            n_clicks=0,
                            style={
                                "padding": "7px 14px",
                                "backgroundColor": "#2563eb",
                                "color": "#ffffff",
                                "border": "none",
                                "borderRadius": "6px",
                                "cursor": "pointer",
                                "fontWeight": "600",
                            },
                        ),
                    ],
                ),
                # Redshift Filter Slider
                html.Div(
                    style={"width": "260px"},
                    children=[
                        html.Label(
                            "Redshift Slice (z):",
                            style={"fontSize": "11px", "color": "#9ca3af"},
                        ),
                        dcc.RangeSlider(
                            id="z-slider",
                            min=0,
                            max=7,
                            step=0.2,
                            value=[0, 7],
                            marks={0: "0", 2: "2", 4: "4", 6: "6"},
                        ),
                    ],
                ),
            ],
        ),
        # Main Viewport + Inspector Split
        html.Div(
            style={"display": "flex", "flex": 1, "overflow": "hidden"},
            children=[
                # 3D Canvas
                html.Div(
                    style={"flex": 3, "position": "relative", "height": "100%"},
                    children=[
                        dcc.Graph(
                            id="cosmic-3d-graph",
                            style={"height": "100%", "width": "100%"},
                            config={"displayModeBar": True},
                        ),
                        # Floating Story Caption Overlay at bottom of 3D viewport
                        html.Div(
                            id="story-banner",
                            style={
                                "position": "absolute",
                                "bottom": "20px",
                                "left": "20px",
                                "right": "20px",
                                "backgroundColor": "rgba(15, 19, 26, 0.88)",
                                "border": "1px solid #374151",
                                "borderRadius": "10px",
                                "padding": "14px 18px",
                                "backdropFilter": "blur(6px)",
                                "pointerEvents": "none",
                            },
                        ),
                    ],
                ),
                # Right Sidebar: Hubble Cutout + Multi-Band Spectrum + Properties
                html.Div(
                    id="inspector-panel",
                    style={
                        "flex": 1.15,
                        "padding": "20px",
                        "borderLeft": "1px solid #1f2937",
                        "backgroundColor": "#111827",
                        "overflowY": "auto",
                    },
                ),
            ],
        ),
    ],
)


# Callback 1: Sync Chapter Buttons, Dropdown, and 3D Clicks to Selected Galaxy Index
@app.callback(
    [
        Output("selected-galaxy-idx", "data"),
        Output("landmark-step", "data"),
        Output("chapter-dropdown", "value"),
    ],
    [
        Input("btn-prev", "n_clicks"),
        Input("btn-next", "n_clicks"),
        Input("chapter-dropdown", "value"),
        Input("cosmic-3d-graph", "clickData"),
    ],
    [State("landmark-step", "data"), State("selected-galaxy-idx", "data")],
)
def update_selection(
    prev_clicks, next_clicks, dropdown_val, click_data, current_step, current_idx
):
    triggered = ctx.triggered_id

    if triggered == "btn-next":
        new_step = (current_step + 1) % len(landmarks)
        return landmarks[new_step]["row_idx"], new_step, new_step

    if triggered == "btn-prev":
        new_step = (current_step - 1) % len(landmarks)
        return landmarks[new_step]["row_idx"], new_step, new_step

    if triggered == "chapter-dropdown" and dropdown_val is not None:
        return landmarks[dropdown_val]["row_idx"], dropdown_val, dropdown_val

    if triggered == "cosmic-3d-graph" and click_data:
        pt = click_data["points"][0]
        if "customdata" in pt:
            clicked_idx = int(pt["customdata"][0])
            return clicked_idx, current_step, dash.no_update

    return current_idx, current_step, current_step


# Callback 2: Update 3D Scene & Camera Focus on Target Galaxy
@app.callback(
    Output("cosmic-3d-graph", "figure"),
    [Input("z-slider", "value"), Input("selected-galaxy-idx", "data")],
)
def update_3d_scene(z_range, selected_idx):
    dff = df[(df["z"] >= z_range[0]) & (df["z"] <= z_range[1])]
    fig = go.Figure()

    sizes = np.clip((30.5 - dff["mag"]) * 1.1, 2.5, 10.0)

    # Main Galaxy Cloud
    fig.add_trace(
        go.Scatter3d(
            x=dff["vx"],
            y=dff["vy"],
            z=dff["vz"],
            mode="markers",
            customdata=np.column_stack(
                [dff.index, dff["ID"], dff["z"], dff["lookback_gyr"]]
            ),
            hovertemplate="<b>UVUDF-%{customdata[1]}</b><br>Redshift z = %{customdata[2]:.3f}<br>Lookback: %{customdata[3]:.2f} Billion Yrs<extra></extra>",
            marker=dict(
                size=sizes,
                color=dff["z"],
                colorscale="Turbo",
                colorbar=dict(title="Redshift (z)", thickness=12, len=0.55, x=0.98),
                opacity=0.88,
            ),
            name="Galaxies",
        )
    )

    # Cluster Wireframe / Translucent Envelopes
    for cid in dff["cluster"].unique():
        if cid == -1:
            continue
        c_pts = dff[dff["cluster"] == cid][["vx", "vy", "vz"]].values
        if len(c_pts) >= 4:
            hull = ConvexHull(c_pts)
            fig.add_trace(
                go.Mesh3d(
                    x=c_pts[:, 0],
                    y=c_pts[:, 1],
                    z=c_pts[:, 2],
                    i=hull.simplices[:, 0],
                    j=hull.simplices[:, 1],
                    k=hull.simplices[:, 2],
                    color="#38bdf8",
                    opacity=0.10,
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # Highlight Target Reticle around Selected Galaxy
    target = df.loc[selected_idx]
    fig.add_trace(
        go.Scatter3d(
            x=[target["vx"]],
            y=[target["vy"]],
            z=[target["vz"]],
            mode="markers+text",
            text=[f"  UVUDF-{int(target['ID'])} (z={target['z']:.2f})"],
            textposition="middle right",
            textfont=dict(color="#38bdf8", size=12),
            marker=dict(
                size=14,
                color="rgba(56, 189, 248, 0.25)",
                line=dict(color="#38bdf8", width=3),
            ),
            hoverinfo="skip",
            name="Selected Target",
        )
    )

    # Smooth Camera Positioning relative to the selected galaxy
    # Normalize target position to camera eye offset so flying to any galaxy frames it cleanly
    max_x = max(abs(df["vx"]).max(), 1.0)
    max_y = max(abs(df["vy"]).max(), 1.0)
    max_z = max(abs(df["vz"]).max(), 1.0)

    tx = target["vx"] / max_x
    ty = target["vy"] / max_y
    tz = (target["vz"] - max_z * 0.5) / (max_z * 0.5)

    camera = dict(
        center=dict(x=tx * 0.4, y=ty * 0.4, z=tz * 0.45),
        eye=dict(x=tx * 0.4 + 0.85, y=ty * 0.4 - 0.85, z=tz * 0.45 + 0.25),
    )

    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#090b10",
        showlegend=False,
        scene=dict(
            xaxis=dict(
                title="Sky Width (RA Scaled)",
                backgroundcolor="#090b10",
                gridcolor="#1f2937",
                showticklabels=False,
            ),
            yaxis=dict(
                title="Sky Height (Dec Scaled)",
                backgroundcolor="#090b10",
                gridcolor="#1f2937",
                showticklabels=False,
            ),
            zaxis=dict(
                title="Cosmic Lookback Depth (z)",
                backgroundcolor="#090b10",
                gridcolor="#1f2937",
            ),
            aspectmode="manual",
            aspectratio=dict(
                x=1.0, y=1.0, z=2.4
            ),  # Balanced proportions instead of razor-thin needle
            camera=camera,
        ),
        clickmode="event+select",
    )
    return fig


# Callback 3: Update Story Banner & Inspector Panel (Hubble Cutout + Real Multi-Band Fluxes)
@app.callback(
    [Output("inspector-panel", "children"), Output("story-banner", "children")],
    [Input("selected-galaxy-idx", "data"), Input("landmark-step", "data")],
)
def update_inspector_and_story(selected_idx, step_idx):
    row = df.loc[selected_idx]
    gal_id = int(row["ID"])
    ra_val, dec_val = row["RA"], row["DEC"]
    z_val = row["z"]

    # Live Sky Cutout Service (DESI Legacy Survey / NOIRLab covers GOODS-S / HUDF reliably)
    sky_cutout_url = f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra_val:.6f}&dec={dec_val:.6f}&layer=ls-dr10&pixscale=0.12&size=160"

    # Build Multi-Wavelength Hubble Photometry Bars from real catalog flux columns
    bands = get_hubble_bands(row)
    band_bars = []
    for name, raw_flux, pct in bands:
        band_bars.append(
            html.Div(
                style={"marginBottom": "6px"},
                children=[
                    html.Div(
                        style={
                            "display": "flex",
                            "justifyContent": "space-between",
                            "fontSize": "11px",
                            "color": "#9ca3af",
                        },
                        children=[html.Span(name), html.Span(f"{raw_flux:.3f} µJy")],
                    ),
                    html.Div(
                        style={
                            "width": "100%",
                            "height": "6px",
                            "backgroundColor": "#1f2937",
                            "borderRadius": "3px",
                        },
                        children=[
                            html.Div(
                                style={
                                    "width": f"{max(pct, 3):.1f}%",
                                    "height": "100%",
                                    "backgroundColor": "#38bdf8",
                                    "borderRadius": "3px",
                                }
                            )
                        ],
                    ),
                ],
            )
        )

    inspector_content = [
        html.Div(
            style={
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "borderBottom": "1px solid #374151",
                "paddingBottom": "8px",
                "marginBottom": "12px",
            },
            children=[
                html.H3(
                    f"UVUDF-{gal_id}",
                    style={"margin": 0, "color": "#38bdf8", "fontSize": "18px"},
                ),
                html.Span(
                    f"z = {z_val:.3f}",
                    style={
                        "backgroundColor": "#1e3a8a",
                        "color": "#93c5fd",
                        "padding": "3px 8px",
                        "borderRadius": "12px",
                        "fontSize": "12px",
                        "fontWeight": "bold",
                    },
                ),
            ],
        ),
        # Sky Image Cutout
        html.Div(
            style={"textAlign": "center", "marginBottom": "14px"},
            children=[
                html.Img(
                    src=sky_cutout_url,
                    style={
                        "width": "170px",
                        "height": "170px",
                        "borderRadius": "8px",
                        "border": "1px solid #374151",
                        "objectFit": "cover",
                        "backgroundColor": "#000",
                    },
                ),
                html.Div(
                    f"Deep Sky Cutout at RA {ra_val:.4f}°, Dec {dec_val:.4f}°",
                    style={"fontSize": "11px", "color": "#9ca3af", "marginTop": "4px"},
                ),
            ],
        ),
        # Cosmological Metrics Table
        html.Table(
            style={
                "width": "100%",
                "fontSize": "13px",
                "lineHeight": "1.9",
                "marginBottom": "16px",
            },
            children=[
                html.Tr(
                    [
                        html.Td("Lookback Time:", style={"color": "#9ca3af"}),
                        html.Td(
                            f"{row['lookback_gyr']:.2f} Billion Years ago",
                            style={"fontWeight": "600"},
                        ),
                    ]
                ),
                html.Tr(
                    [
                        html.Td("Age of Universe:", style={"color": "#9ca3af"}),
                        html.Td(f"{row['universe_age_gyr']:.2f} Billion Years old"),
                    ]
                ),
                html.Tr(
                    [
                        html.Td("Comoving Dist:", style={"color": "#9ca3af"}),
                        html.Td(
                            f"{row['dist_mpc']:,.0f} Mpc ({row['dist_mpc']*3.262/1000:.1f} Gly)"
                        ),
                    ]
                ),
                html.Tr(
                    [
                        html.Td("Redshift Source:", style={"color": "#9ca3af"}),
                        html.Td(row["z_type"]),
                    ]
                ),
                html.Tr(
                    [
                        html.Td("Optical Mag:", style={"color": "#9ca3af"}),
                        html.Td(f"{row['mag']:.2f} AB (F775W)"),
                    ]
                ),
                html.Tr(
                    [
                        html.Td("Ellipticity / Size:", style={"color": "#9ca3af"}),
                        html.Td(f"{row['ELLIPTICITY']:.2f} / {row['FWHM']:.1f} px"),
                    ]
                ),
            ],
        ),
        # Hubble Multi-Band Spectral Energy Distribution
        html.Div(
            style={"borderTop": "1px solid #374151", "paddingTop": "12px"},
            children=[
                html.Div(
                    "Hubble Multi-Band Spectral Profile (UV → IR)",
                    style={
                        "fontSize": "12px",
                        "fontWeight": "600",
                        "color": "#e5e7eb",
                        "marginBottom": "8px",
                    },
                ),
                *band_bars,
            ],
        ),
    ]

    # Story Banner Content
    lm = landmarks[step_idx]
    story_content = [
        html.Div(
            style={
                "fontSize": "13px",
                "fontWeight": "bold",
                "color": "#38bdf8",
                "marginBottom": "4px",
            },
            children=lm["title"],
        ),
        html.Div(
            style={"fontSize": "12.5px", "color": "#d1d5db", "lineHeight": "1.45"},
            children=lm["narrative"],
        ),
    ]

    return inspector_content, story_content


if __name__ == "__main__":
    app.run(debug=True)
