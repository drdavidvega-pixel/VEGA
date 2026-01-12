import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Happiness Dashboard", layout="wide")

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

DATA_PATH = "happiness_2023.csv"
df = load_data(DATA_PATH)

# --- Column checks / aliases ---
REQ_COLS = {
    "country": "Country name",
    "year": "year",
    "life": "Life Ladder",
    "gdp": "Log GDP per capita",
    "support": "Social support",
    "health": "Healthy life expectancy at birth",
    "freedom": "Freedom to make life choices",
    "generosity": "Generosity",
    "pos": "Positive affect",
    "neg": "Negative affect",
    "corr": "Perceptions of corruption",
}
missing = [v for v in REQ_COLS.values() if v not in df.columns]
if missing:
    st.error(f"Missing required columns in CSV: {missing}")
    st.stop()

df = df.copy()
df[REQ_COLS["year"]] = pd.to_numeric(df[REQ_COLS["year"]], errors="coerce").astype("Int64")

# --- Sidebar controls ---
st.sidebar.title("Controls")

min_year = int(df[REQ_COLS["year"]].min())
max_year = int(df[REQ_COLS["year"]].max())

year_range = st.sidebar.slider("Year range", min_value=min_year, max_value=max_year, value=(max(2008, min_year), max_year))
yr0, yr1 = year_range

countries_all = sorted(df[REQ_COLS["country"]].dropna().unique().tolist())
default_countries = [c for c in ["United States", "United Kingdom", "Finland", "Afghanistan", "Costa Rica"] if c in countries_all]
countries_sel = st.sidebar.multiselect("Countries (for country trend)", options=countries_all, default=default_countries)

rank_year = st.sidebar.selectbox("Ranking year", options=list(range(min_year, max_year+1)), index=(max_year-min_year))
top_n = st.sidebar.number_input("Ranking: show top N and bottom N", min_value=5, max_value=50, value=10, step=5)

radar_country = st.sidebar.selectbox("Radar country", options=countries_all, index=(countries_all.index("United States") if "United States" in countries_all else 0))
radar_year = st.sidebar.selectbox("Radar year (latest within range by default)", options=list(range(min_year, max_year+1)), index=(yr1-min_year))

use_latest_within_range = st.sidebar.checkbox("Radar: use latest year within selected range", value=True)
if use_latest_within_range:
    # pick latest available for selected country within chosen year range
    tmp = df[(df[REQ_COLS["country"]] == radar_country) & (df[REQ_COLS["year"]].between(yr0, yr1))]
    if tmp[REQ_COLS["year"]].notna().any():
        radar_year = int(tmp[REQ_COLS["year"]].max())

st.sidebar.markdown("---")
st.sidebar.caption("Tip: Hover charts for tooltips. Use the camera icon to export PNG from Plotly.")

# --- Filtered data for year range ---
df_range = df[df[REQ_COLS["year"]].between(yr0, yr1)].copy()

st.title("Happiness Dashboard")
st.write(f"Using **{DATA_PATH}**. Year range: **{yr0}–{yr1}**.")

# =========================
# Row 1: Global trend + Country trend
# =========================
c1, c2 = st.columns((1, 1))

with c1:
    st.subheader("Global average happiness over time")
    g = df_range.groupby(REQ_COLS["year"], dropna=True)[REQ_COLS["life"]].mean().reset_index().dropna()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g[REQ_COLS["year"]], y=g[REQ_COLS["life"]], mode="lines+markers", name="Global average"))
    # linear trend over displayed range
    if len(g) >= 2:
        x = g[REQ_COLS["year"]].astype(float).to_numpy()
        y = g[REQ_COLS["life"]].astype(float).to_numpy()
        coef = np.polyfit(x, y, 1)
        trend = np.polyval(coef, x)
        fig.add_trace(go.Scatter(x=g[REQ_COLS["year"]], y=trend, mode="lines", name="Trend", line=dict(dash="dash")))
    fig.update_layout(template="plotly_white", height=420, margin=dict(l=10,r=10,t=40,b=10),
                      xaxis_title="Year", yaxis_title="Life Ladder",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("Country happiness trend")
    if not countries_sel:
        st.info("Select one or more countries in the sidebar.")
    else:
        sub = df_range[df_range[REQ_COLS["country"]].isin(countries_sel)].dropna(subset=[REQ_COLS["life"]])
        sub = sub.sort_values([REQ_COLS["country"], REQ_COLS["year"]])
        fig2 = px.line(sub, x=REQ_COLS["year"], y=REQ_COLS["life"], color=REQ_COLS["country"], markers=True, template="plotly_white")
        fig2.update_layout(height=420, margin=dict(l=10,r=10,t=40,b=10), xaxis_title="Year", yaxis_title="Life Ladder")
        st.plotly_chart(fig2, use_container_width=True)

# =========================
# Row 2: Radar + Ranking
# =========================
c3, c4 = st.columns((1, 1))

with c3:
    st.subheader("Radar profile (0–5, min–max within year)")
    indicators = [
        (REQ_COLS["life"], "Life satisfaction"),
        (REQ_COLS["gdp"], "GDP"),
        (REQ_COLS["support"], "Social support"),
        (REQ_COLS["health"], "Health"),
        (REQ_COLS["freedom"], "Freedom"),
        (REQ_COLS["generosity"], "Generosity"),
        (REQ_COLS["pos"], "Positive affect"),
        (REQ_COLS["corr"], "Corruption (perceptions)"),
    ]

    cols = [c for c,_ in indicators]
    labs = [l for _,l in indicators]

    dfy = df[df[REQ_COLS["year"]] == radar_year][[REQ_COLS["country"]] + cols].dropna()
    if dfy.empty:
        st.warning(f"No complete data for radar indicators in {radar_year}. Try another year.")
    else:
        mins = dfy[cols].min()
        maxs = dfy[cols].max()

        def mm05(x):
            return ((x - mins) / (maxs - mins)).clip(0, 1) * 5

        ga = mm05(dfy[cols].mean())
        row = dfy[dfy[REQ_COLS["country"]] == radar_country]
        if row.empty:
            st.warning(f"{radar_country} has missing radar indicators in {radar_year}. Try another year/country.")
        else:
            us = mm05(row.iloc[0][cols].astype(float))

            theta = labs + [labs[0]]
            r_us = list(us.values) + [us.values[0]]
            r_ga = list(ga.values) + [ga.values[0]]

            fig3 = go.Figure()
            fig3.add_trace(go.Scatterpolar(
                r=r_ga, theta=theta, mode="lines+markers", name="Global Average",
                line=dict(color="#006144", width=3),
                marker=dict(symbol="circle", size=9, color="white", line=dict(color="#006144", width=2)),
            ))
            fig3.add_trace(go.Scatterpolar(
                r=r_us, theta=theta, mode="lines+markers", name=radar_country,
                line=dict(color="#82C503", width=3),
                marker=dict(symbol="circle", size=10, color="white", line=dict(color="#82C503", width=2)),
                fill="toself", fillcolor="rgba(130,197,3,0.10)"
            ))
            fig3.update_layout(
                template="plotly_white",
                height=460,
                margin=dict(l=10,r=10,t=40,b=10),
                polar=dict(
                    radialaxis=dict(range=[0,5], tickmode="array", tickvals=[1,2,3,4,5]),
                    angularaxis=dict(direction="clockwise", rotation=90)
                ),
                legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="center", x=0.5),
                title=dict(text=f"{radar_country} Profile — {radar_year}", x=0.5)
            )
            st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.subheader("Country ranking snapshot")
    d = df[df[REQ_COLS["year"]] == rank_year][[REQ_COLS["country"], REQ_COLS["life"]]].dropna()
    if d.empty:
        st.warning(f"No data for {rank_year}.")
    else:
        d = d.sort_values(REQ_COLS["life"], ascending=False)
        rank = pd.concat([d.head(int(top_n)), d.tail(int(top_n))]).sort_values(REQ_COLS["life"], ascending=False)
        fig4 = px.bar(
            rank,
            x=REQ_COLS["life"], y=REQ_COLS["country"], orientation="h",
            color=REQ_COLS["life"], color_continuous_scale="Spectral",
            template="plotly_white",
        )
        fig4.update_layout(height=460, margin=dict(l=10,r=10,t=40,b=10),
                           yaxis=dict(autorange="reversed"),
                           xaxis_title="Life Ladder", yaxis_title="Country",
                           title=dict(text=f"Top {top_n} and Bottom {top_n} Countries — {rank_year}", x=0.5))
        st.plotly_chart(fig4, use_container_width=True)

# =========================
# Row 3: Distribution view
# =========================
st.subheader("Distribution of happiness by year (box/violin)")
dist_kind = st.radio("Choose plot type", options=["Box", "Violin"], horizontal=True)
df_dist = df_range[[REQ_COLS["year"], REQ_COLS["life"]]].dropna()
if df_dist.empty:
    st.warning("No data in selected year range.")
else:
    if dist_kind == "Box":
        fig5 = px.box(df_dist, x=REQ_COLS["year"], y=REQ_COLS["life"], color=REQ_COLS["year"],
                      color_discrete_sequence=px.colors.diverging.Spectral, points=False, template="plotly_white")
    else:
        fig5 = px.violin(df_dist, x=REQ_COLS["year"], y=REQ_COLS["life"], color=REQ_COLS["year"],
                         color_discrete_sequence=px.colors.diverging.Spectral, box=True, points=False, template="plotly_white")
    fig5.update_layout(height=420, margin=dict(l=10,r=10,t=40,b=10), showlegend=False,
                       xaxis_title="Year", yaxis_title="Life Ladder")
    st.plotly_chart(fig5, use_container_width=True)

# Footer
st.caption("Built with Streamlit + Plotly. Place happiness_2023.csv in the same folder as this app.py.")
