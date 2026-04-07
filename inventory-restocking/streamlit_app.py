import streamlit as st
import pandas as pd
import plotly.express as px
import streamlit.components.v1 as components
import plotly.io as pio
import time

# --- FORCED STABILITY ---
pio.json_engine = "json"

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Inventory Optimizer", layout="wide", page_icon="📦")

# --- THE "ULTIMATE VISIBILITY" CSS INJECTION ---
st.markdown("""
    <style>
    /* 1. Global Reset: Force Light Mode colors */
    html, body, [data-testid="stAppViewContainer"], .main {
        background-color: #f0f2f6 !important;
        color: #111827 !important;
    }

    /* 2. DROPDOWN (SELECTBOX) FIX: Force text visibility in the list */
    div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #111827 !important;
    }
    
    /* Target the dropdown menu items specifically */
    ul[role="listbox"] li {
        background-color: #ffffff !important;
        color: #111827 !important;
    }

    /* 3. Metric Cards: High Contrast */
    [data-testid="stMetric"] {
        background-color: #ffffff !important;
        border: 2px solid #2563eb !important;
        padding: 15px !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important;
    }
    
    [data-testid="stMetricLabel"] > div {
        color: #374151 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] > div {
        color: #1d4ed8 !important;
        font-weight: 800 !important;
    }

    /* 4. Force all Text to Dark */
    h1, h2, h3, h4, h5, h6, p, label, span, .stMarkdown {
        color: #111827 !important;
    }

    /* 5. Sidebar Force-Light */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #d1d5db;
    }
    [data-testid="stSidebar"] * {
        color: #111827 !important;
    }

    /* 6. Button Styling */
    .stButton>button {
        background-color: #2563eb !important;
        color: white !important;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# --- DATA LOADING ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/supply_chain_dataset1.csv")
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return None

df = load_data()

if df is not None:
    # --- SIDEBAR ---
    st.sidebar.title("🕹️ Control Panel")
    all_skus = sorted(df['SKU_ID'].unique())
    selected_sku = st.sidebar.selectbox("Select Product ID", all_skus)
    
    st.sidebar.divider()
    st.sidebar.subheader("📅 Display Range")
    days_to_show = st.sidebar.slider("Days to View on Chart", 7, 180, 45)

    # --- DATA PROCESSING ---
    sku_full_data = df[df['SKU_ID'] == selected_sku].sort_values('Date')
    latest_row = sku_full_data.iloc[-1]
    chart_data = sku_full_data.tail(days_to_show)

    # --- MAIN DASHBOARD ---
    st.title("📦 Inventory Restocking AI")
    st.markdown(f"### Currently Viewing: **{selected_sku}**")
    st.markdown(f"**Region:** {latest_row['Region']} | **Warehouse:** {latest_row['Warehouse_ID']}")

    # --- ROW 1: METRICS ---
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Inventory Level", f"{latest_row['Inventory_Level']} Units")
    with m2:
        st.metric("Avg Daily Demand", f"{int(sku_full_data['Units_Sold'].mean())}")
    with m3:
        st.metric("Reorder Point", f"{latest_row['Reorder_Point']}")
    with m4:
        st.metric("Lead Time", f"{latest_row['Supplier_Lead_Time_Days']} Days")

    # --- ROW 2: CHART ---
   # --- ROW 2: CHART (STABLE NATIVE VERSION) ---
    st.divider()
    st.subheader(f"📈 Demand Trends ({days_to_show} Day Window)")

# Prepare data for the native chart
    chart_df = chart_data.set_index('Date')[['Units_Sold', 'Demand_Forecast']]

# Streamlit's native chart is high-performance and doesn't use orjson
    st.line_chart(chart_df, height=400)
    # --- ROW 3: AI DECISION ---
    st.divider()
    col_btn, col_info = st.columns([1, 2])
    
    with col_btn:
        st.markdown("#### 🤖 AI Recommendation")
        if st.button("🚀 Run Logic Analysis", use_container_width=True):
            with st.spinner("Analyzing environment..."):
                time.sleep(1)
                if latest_row['Inventory_Level'] <= latest_row['Reorder_Point']:
                    st.error(f"**ORDER REQUIRED!**")
                else:
                    st.success("**STOCK OPTIMAL**")
                    st.balloons()

    with col_info:
        with st.expander("Show Logic Parameters"):
            st.markdown(f"**Supplier:** {latest_row['Supplier_ID']}")
            st.markdown(f"**Status:** {'🔴 High Stockout Risk' if latest_row['Stockout_Flag'] else '🟢 Safe'}")

    # --- ROW 4: DATA PREVIEW ---
    with st.expander("📂 Raw Data Preview"):
        st.dataframe(sku_full_data.tail(50), use_container_width=True)

else:
    st.error("Dataset not found in 'data/supply_chain_dataset1.csv'")