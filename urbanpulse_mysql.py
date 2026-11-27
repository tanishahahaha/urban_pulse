"""UrbanPulse - run with: streamlit run urbanpulse_mysql.py (see README for MySQL settings)."""
from __future__ import annotations

import os
import re
import warnings
from datetime import datetime
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.engine import URL
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score, mean_absolute_error,
    mean_squared_error, r2_score, silhouette_score
)

st.set_page_config(page_title="UrbanPulse", page_icon="U", layout="wide")
st.markdown(r'''
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
:root {
 --bg:#f2f4f7; --card:#ffffff; --line:#e2e6ec; --ink:#16202c; --muted:#6a7584;
 --accent:#0f7b6c; --accent-dark:#0a5a4f; --side:#101923; --side-hover:#1b2835;
}
html, body, .stApp, .stApp button, .stApp input, .stApp textarea, .stApp select {font-family:'DM Sans',system-ui,sans-serif;}
.stApp {background:var(--bg);color:var(--ink);}
.block-container {max-width:1400px;padding-top:2.2rem;padding-bottom:3rem;}
[data-testid="stHeader"] {background:transparent;}

/* sidebar */
[data-testid="stSidebar"] {background:var(--side);}
[data-testid="stSidebar"] * {color:#d5dce4;}
[data-testid="stSidebar"] .side-logo {font-size:20px;font-weight:700;color:#fff;letter-spacing:-.3px;padding:6px 4px 18px;}
[data-testid="stSidebar"] .side-logo span {color:#3ecdb5;}
[data-testid="stSidebar"] [data-testid="stRadio"] > div {gap:2px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:9px 12px;border-radius:8px;width:100%;cursor:pointer;}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {display:none;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:var(--side-hover);}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:var(--side-hover);box-shadow:inset 3px 0 0 #3ecdb5;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {color:#fff;font-weight:600;}
[data-testid="stSidebar"] [data-testid="stButton"] button {background:transparent;color:#d5dce4;border:1px solid #2c3a49;border-radius:8px;font-weight:500;}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {border-color:#3ecdb5;color:#fff;}

/* headings */
.page-title {font-size:28px;font-weight:700;letter-spacing:-.6px;color:var(--ink);margin:0 0 22px;line-height:1.2;}
h3,h4 {color:var(--ink);font-weight:600;letter-spacing:-.2px;}
.stApp [data-testid="stWidgetLabel"] p, .stApp label, .stApp [data-testid="stMarkdownContainer"] p {color:var(--ink);}

/* metrics */
[data-testid="stMetric"] {background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:10px;padding:14px 18px;}
[data-testid="stMetricLabel"] p {color:var(--muted);font-size:13px;font-weight:500;}
[data-testid="stMetricValue"] {color:var(--ink);font-size:28px;font-weight:700;}

/* buttons */
.stButton>button,[data-testid="stFormSubmitButton"] button {background:var(--accent);color:#fff;border:0;border-radius:8px;padding:.5rem 1.1rem;font-weight:600;}
.stButton>button:hover,[data-testid="stFormSubmitButton"] button:hover {background:var(--accent-dark);color:#fff;}

/* inputs */
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,textarea {background:var(--card)!important;border-color:var(--line)!important;border-radius:8px!important;}

/* tables, tabs, misc */
[data-testid="stDataFrame"],[data-testid="stTable"] {border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card);}
[data-testid="stTabs"] [role="tablist"] {gap:6px;border-bottom:1px solid var(--line);}
[data-testid="stTabs"] button {color:var(--muted);font-size:14px;font-weight:500;}
[data-testid="stTabs"] button[aria-selected="true"] {color:var(--accent);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:var(--accent);}
div[data-testid="stAlert"] {border-radius:8px;}
div[data-testid="stExpander"] {background:var(--card);border:1px solid var(--line);border-radius:10px;}
hr {border-color:var(--line);}
</style>
''', unsafe_allow_html=True)

DOMAINS = ["water", "electricity", "traffic"]
UNITS = {"water": "kL", "electricity": "kWh", "traffic": "vehicles/hour"}
ZONES = ["Central", "Riverside", "Tech Park", "Old Town", "North Hills"]
START_DATE = "2025-06-01"
DAYS = 60

def make_engine():
    host = os.getenv("MYSQL_HOST", "localhost")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    user = os.getenv("MYSQL_USER", "root")
    password = os.getenv("MYSQL_PASSWORD", "")
    database = os.getenv("MYSQL_DATABASE", "urbanpulse")
    url = URL.create("mysql+pymysql", username=user, password=password,
                     host=host, port=port, database=database,
                     query={"charset": "utf8mb4"})
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800)

@st.cache_resource
def get_engine():
    return make_engine()

engine = None
try:
    engine = get_engine()
    with engine.connect() as con:
        con.execute(text("SELECT 1"))
except Exception as exc:
    st.error("Could not connect to MySQL. Check that the server is running and your MYSQL_* variables are set.")
    st.exception(exc)
    st.stop()

def generate_source_data(seed=17):
    rng = np.random.default_rng(seed)
    zones = pd.DataFrame({
        "zone_id": range(1, 6), "zone_name": ZONES,
        "population": [48000, 35000, 22000, 18000, 27000]
    })
    btypes = ["Residential", "Commercial", "Industrial", "Junction"]
    buildings, sensors = [], []
    bid = sid = 1
    for zid, zname in zip(zones.zone_id, zones.zone_name):
        for typ in btypes:
            buildings.append((bid, zid, f"{zname} {typ}", typ))
            domains = ["traffic"] if typ == "Junction" else ["water", "electricity"]
            for domain in domains:
                sensors.append((sid, bid, DOMAINS.index(domain)+1, "2023-01-01"))
                sid += 1
            bid += 1
    hours = pd.date_range(START_DATE, periods=DAYS*24, freq="h")
    weather_rows = []
    for ts in hours:
        temp = 29 + 5*np.sin(2*np.pi*(ts.hour-9)/24) + rng.normal(0, 1.5)
        rain = float(rng.exponential(3)) if rng.random() < .07 else 0.0
        weather_rows.append((ts.to_pydatetime(), round(temp,2), round(rain,2)))
    type_by_building = {b[0]: b[3] for b in buildings}
    raw = []
    for sensor_id, building_id, domain_id, _ in sensors:
        domain, typ = DOMAINS[domain_id-1], type_by_building[building_id]
        base = {
            ("water","Residential"):8, ("water","Commercial"):16, ("water","Industrial"):32,
            ("electricity","Residential"):13, ("electricity","Commercial"):45, ("electricity","Industrial"):95,
            ("traffic","Junction"):420
        }[(domain,typ)]
        for ts in hours:
            h = ts.hour
            if domain == "water":
                shape = .35 + .9*np.exp(-((h-7)/2.2)**2) + .8*np.exp(-((h-19)/2.5)**2)
            elif domain == "electricity":
                shape = .45 + .35*np.exp(-((h-7)/2.5)**2) + .9*np.exp(-((h-20)/2.7)**2)
            else:
                shape = .25 + np.exp(-((h-8)/2)**2) + 1.05*np.exp(-((h-18)/2.2)**2)
            value = base*shape*rng.normal(1,.07)
            if domain == "electricity":
                value *= 1 + .025*(29+5*np.sin(2*np.pi*(h-9)/24)-29)
            if domain == "traffic" and ts.dayofweek >= 5:
                value *= .8
            raw.append((sensor_id, ts.to_pydatetime(), round(max(value,0),3)))
    raw_df = pd.DataFrame(raw, columns=["sensor_id","ts","value"])
    # Inject known anomalies into unique, valid sensor-hours BEFORE adding dirty feed rows.
    # This guarantees labels survive the ETL de-duplication step.
    truth = []
    anomaly_rng = np.random.default_rng(seed+1)
    for domain_id, domain_name in enumerate(DOMAINS, start=1):
        domain_sensor_ids = [row[0] for row in sensors if row[2] == domain_id]
        candidates = raw_df[raw_df.sensor_id.isin(domain_sensor_ids)].index.to_numpy()
        chosen = anomaly_rng.choice(candidates, size=min(45, len(candidates)), replace=False)
        for idx in chosen:
            original = raw_df.loc[idx, "value"]
            raw_df.loc[idx, "value"] = round(max(float(original), 1.0) * anomaly_rng.uniform(4.5, 6.0), 3)
            truth.append((int(raw_df.loc[idx, "sensor_id"]), raw_df.loc[idx, "ts"].to_pydatetime()))
    # Add dirty feed records and duplicates to make ETL demonstrable.
    raw_df = pd.concat([raw_df, raw_df.sample(frac=.01, random_state=2)], ignore_index=True)
    miss = rng.choice(raw_df.index, max(1,int(len(raw_df)*.003)), replace=False)
    neg = rng.choice(np.setdiff1d(raw_df.index,miss), max(1,int(len(raw_df)*.001)), replace=False)
    bad_dates = rng.choice(raw_df.index, max(1,int(len(raw_df)*.001)), replace=False)
    raw_df.loc[miss,"value"] = np.nan
    raw_df.loc[neg,"value"] = -raw_df.loc[neg,"value"].abs()
    raw_df.loc[bad_dates,"ts"] = pd.NaT
    return zones, pd.DataFrame(buildings,columns=["building_id","zone_id","building_name","building_type"]), \
           pd.DataFrame([(1,"water","kL"),(2,"electricity","kWh"),(3,"traffic","vehicles/hour")],
                        columns=["domain_id","domain_name","unit"]), \
           pd.DataFrame(sensors,columns=["sensor_id","building_id","domain_id","install_date"]), \
           pd.DataFrame(weather_rows,columns=["ts","temp_c","rainfall_mm"]), raw_df, truth

def table_exists(con, name):
    return inspect(con).has_table(name)

def initialize_database(force=False):
    """Build normalized operational tables, clean data, star schema and KPI snapshot."""
    zones,bld,domains,sensors,weather,raw,truth = generate_source_data()
    with engine.begin() as con:
        if force:
            # Views and routines are schema objects, not tables; remove them first.
            con.execute(text("DROP VIEW IF EXISTS vw_zone_resource_totals"))
            con.execute(text("DROP PROCEDURE IF EXISTS sp_refresh_daily_kpi"))
            con.execute(text("SET FOREIGN_KEY_CHECKS=0"))
            for name in ["fact_resource","mv_daily_zone_kpi","dim_weather","dim_sensor","dim_building","dim_zone",
                         "dim_time","dim_date","injected_anomaly","measurement","raw_measurement","weather",
                         "sensor","resource_domain","building","city_zone"]:
                con.execute(text(f"DROP TABLE IF EXISTS {name}"))
            con.execute(text("SET FOREIGN_KEY_CHECKS=1"))
        if table_exists(con,"fact_resource"):
            return
        ddl = [
        """CREATE TABLE city_zone(zone_id INT PRIMARY KEY,zone_name VARCHAR(80) NOT NULL UNIQUE,
           population INT NOT NULL CHECK(population>0)) ENGINE=InnoDB""",
        """CREATE TABLE building(building_id INT PRIMARY KEY,zone_id INT NOT NULL,
           building_name VARCHAR(120) NOT NULL UNIQUE,building_type VARCHAR(30) NOT NULL,
           CONSTRAINT fk_building_zone FOREIGN KEY(zone_id) REFERENCES city_zone(zone_id)) ENGINE=InnoDB""",
        """CREATE TABLE resource_domain(domain_id INT PRIMARY KEY,domain_name VARCHAR(30) NOT NULL UNIQUE,
           unit VARCHAR(30) NOT NULL) ENGINE=InnoDB""",
        """CREATE TABLE sensor(sensor_id INT PRIMARY KEY,building_id INT NOT NULL,domain_id INT NOT NULL,
           install_date DATE NOT NULL,UNIQUE KEY uq_sensor_building_domain(building_id,domain_id),
           FOREIGN KEY(building_id) REFERENCES building(building_id),
           FOREIGN KEY(domain_id) REFERENCES resource_domain(domain_id)) ENGINE=InnoDB""",
        """CREATE TABLE weather(ts DATETIME PRIMARY KEY,temp_c DECIMAL(6,2),rainfall_mm DECIMAL(7,2) NOT NULL) ENGINE=InnoDB""",
        """CREATE TABLE raw_measurement(raw_id BIGINT AUTO_INCREMENT PRIMARY KEY,sensor_id INT NOT NULL,
           ts DATETIME NULL,value DECIMAL(12,3) NULL) ENGINE=InnoDB""",
        """CREATE TABLE measurement(measurement_id BIGINT AUTO_INCREMENT PRIMARY KEY,sensor_id INT NOT NULL,
           ts DATETIME NOT NULL,value DECIMAL(12,3) NOT NULL CHECK(value>=0),
           UNIQUE KEY uq_measurement_sensor_ts(sensor_id,ts),
           FOREIGN KEY(sensor_id) REFERENCES sensor(sensor_id),
           INDEX ix_measurement_ts(ts)) ENGINE=InnoDB""",
        """CREATE TABLE injected_anomaly(sensor_id INT NOT NULL,ts DATETIME NOT NULL,
           PRIMARY KEY(sensor_id,ts),FOREIGN KEY(sensor_id) REFERENCES sensor(sensor_id)) ENGINE=InnoDB""",
        """CREATE TABLE dim_date(date_key INT PRIMARY KEY,full_date DATE NOT NULL UNIQUE,year INT,month INT,
           month_name VARCHAR(20),day INT,weekday VARCHAR(20),is_weekend TINYINT) ENGINE=InnoDB""",
        """CREATE TABLE dim_time(hour_key INT PRIMARY KEY,day_part VARCHAR(20) NOT NULL) ENGINE=InnoDB""",
        """CREATE TABLE dim_zone(zone_key INT PRIMARY KEY,zone_name VARCHAR(80),population INT) ENGINE=InnoDB""",
        """CREATE TABLE dim_building(building_key INT PRIMARY KEY,zone_key INT NOT NULL,building_name VARCHAR(120),
           building_type VARCHAR(30),FOREIGN KEY(zone_key) REFERENCES dim_zone(zone_key)) ENGINE=InnoDB""",
        """CREATE TABLE dim_sensor(sensor_key INT PRIMARY KEY,building_key INT NOT NULL,domain VARCHAR(30),
           unit VARCHAR(30),install_date DATE,FOREIGN KEY(building_key) REFERENCES dim_building(building_key)) ENGINE=InnoDB""",
        """CREATE TABLE dim_weather(weather_key BIGINT AUTO_INCREMENT PRIMARY KEY,ts DATETIME NOT NULL UNIQUE,
           temp_c DECIMAL(6,2),rainfall_mm DECIMAL(7,2),is_rainy TINYINT) ENGINE=InnoDB""",
        """CREATE TABLE fact_resource(date_key INT NOT NULL,hour_key INT NOT NULL,zone_key INT NOT NULL,
           building_key INT NOT NULL,sensor_key INT NOT NULL,weather_key BIGINT NOT NULL,domain VARCHAR(30) NOT NULL,
           value DECIMAL(12,3) NOT NULL,
           PRIMARY KEY(sensor_key,date_key,hour_key),
           FOREIGN KEY(date_key) REFERENCES dim_date(date_key),
           FOREIGN KEY(hour_key) REFERENCES dim_time(hour_key),
           FOREIGN KEY(zone_key) REFERENCES dim_zone(zone_key),
           FOREIGN KEY(building_key) REFERENCES dim_building(building_key),
           FOREIGN KEY(sensor_key) REFERENCES dim_sensor(sensor_key),
           FOREIGN KEY(weather_key) REFERENCES dim_weather(weather_key),
           INDEX ix_fact_date_domain(date_key,domain),INDEX ix_fact_zone_domain(zone_key,domain),
           INDEX ix_fact_sensor_hour(sensor_key,hour_key)) ENGINE=InnoDB""",
        """CREATE TABLE mv_daily_zone_kpi(domain VARCHAR(30),date_key INT,zone_key INT,total_value DECIMAL(18,3),
           avg_value DECIMAL(18,3),peak_value DECIMAL(18,3),PRIMARY KEY(domain,date_key,zone_key)) ENGINE=InnoDB"""
        ]
        for statement in ddl:
            con.execute(text(statement))
        zones.to_sql("city_zone",con,if_exists="append",index=False)
        bld.to_sql("building",con,if_exists="append",index=False)
        domains.to_sql("resource_domain",con,if_exists="append",index=False)
        sensors.to_sql("sensor",con,if_exists="append",index=False)
        weather.to_sql("weather",con,if_exists="append",index=False)
        raw.to_sql("raw_measurement",con,if_exists="append",index=False)
        # ETL: remove invalid dates, de-duplicate, invalidate negative values and interpolate.
        clean = raw.dropna(subset=["ts"]).drop_duplicates(["sensor_id","ts"]).copy()
        clean.loc[clean.value<0,"value"] = np.nan
        clean = clean.sort_values(["sensor_id","ts"])
        clean["value"] = clean.groupby("sensor_id")["value"].transform(
            lambda s:s.interpolate(limit_direction="both"))
        clean = clean.dropna(subset=["value"])
        clean.to_sql("measurement",con,if_exists="append",index=False)
        # Keep anomaly truth labels only when corresponding cleaned measurement exists.
        valid = set(zip(clean.sensor_id.astype(int),pd.to_datetime(clean.ts)))
        truth = [(sid,ts) for sid,ts in truth if (sid,pd.Timestamp(ts)) in valid]
        if truth:
            pd.DataFrame(truth,columns=["sensor_id","ts"]).to_sql("injected_anomaly",con,if_exists="append",index=False)
        days = pd.date_range(START_DATE,periods=DAYS,freq="D")
        date_dim = pd.DataFrame({
            "date_key":days.strftime("%Y%m%d").astype(int),"full_date":days.date,
            "year":days.year,"month":days.month,"month_name":days.strftime("%B"),
            "day":days.day,"weekday":days.strftime("%A"),"is_weekend":(days.dayofweek>=5).astype(int)
        })
        date_dim.to_sql("dim_date",con,if_exists="append",index=False)
        pd.DataFrame({"hour_key":range(24),"day_part":[
            "night" if h<6 else "morning" if h<12 else "afternoon" if h<18 else "evening"
            for h in range(24)]}).to_sql("dim_time",con,if_exists="append",index=False)
        con.execute(text("INSERT INTO dim_zone SELECT zone_id,zone_name,population FROM city_zone"))
        con.execute(text("INSERT INTO dim_building SELECT building_id,zone_id,building_name,building_type FROM building"))
        con.execute(text("""INSERT INTO dim_sensor
            SELECT s.sensor_id,s.building_id,d.domain_name,d.unit,s.install_date
            FROM sensor s JOIN resource_domain d ON d.domain_id=s.domain_id"""))
        con.execute(text("""INSERT INTO dim_weather(ts,temp_c,rainfall_mm,is_rainy)
            SELECT ts,temp_c,rainfall_mm,CASE WHEN rainfall_mm>=1 THEN 1 ELSE 0 END FROM weather"""))
        con.execute(text("""INSERT INTO fact_resource
            SELECT DATE_FORMAT(m.ts,'%Y%m%d')+0,HOUR(m.ts),b.zone_id,b.building_id,s.sensor_id,
                   w.weather_key,d.domain_name,m.value
            FROM measurement m JOIN sensor s ON s.sensor_id=m.sensor_id
            JOIN building b ON b.building_id=s.building_id
            JOIN resource_domain d ON d.domain_id=s.domain_id
            JOIN dim_weather w ON w.ts=m.ts"""))
        con.execute(text("""INSERT INTO mv_daily_zone_kpi
            SELECT domain,date_key,zone_key,SUM(value),AVG(value),MAX(value)
            FROM fact_resource GROUP BY domain,date_key,zone_key"""))
        # Stored procedure for refreshing the KPI summary. MySQL requires procedure DDL outside transactions.
    create_mysql_objects()

def create_mysql_objects():
    with engine.connect() as con:
        con.execute(text("DROP PROCEDURE IF EXISTS sp_refresh_daily_kpi"))
        con.commit()
        con.exec_driver_sql("""
        CREATE PROCEDURE sp_refresh_daily_kpi()
        BEGIN
            DELETE FROM mv_daily_zone_kpi;
            INSERT INTO mv_daily_zone_kpi
            SELECT domain,date_key,zone_key,SUM(value),AVG(value),MAX(value)
            FROM fact_resource GROUP BY domain,date_key,zone_key;
        END
        """)
        con.commit()
        con.execute(text("CREATE OR REPLACE VIEW vw_zone_resource_totals AS "
                         "SELECT z.zone_name,f.domain,SUM(f.value) total_value "
                         "FROM fact_resource f JOIN dim_zone z ON z.zone_key=f.zone_key "
                         "GROUP BY z.zone_name,f.domain"))
        con.commit()

def df_query(sql, params=None):
    with engine.connect() as con:
        return pd.read_sql(text(sql),con,params=params or {})

def refresh_summary():
    with engine.connect() as con:
        con.exec_driver_sql("CALL sp_refresh_daily_kpi()")
        con.commit()

# Initialize trial data if the schema is not present.
try:
    with engine.connect() as con:
        exists = inspect(con).has_table("fact_resource")
    if not exists:
        with st.spinner("Setting up database..."):
            initialize_database()
except Exception as exc:
    st.error("Database setup failed.")
    st.exception(exc)
    st.stop()

with st.sidebar:
    st.markdown("<div class='side-logo'>Urban<span>Pulse</span></div>", unsafe_allow_html=True)
    page = st.radio("Menu",["Dashboard","Database & ETL","SQL Lab","ML Anomaly Detection",
                            "ML Forecasting","ML Building Clusters","Ask UrbanPulse"],
                    label_visibility="collapsed")
    st.divider()
    if st.button("Rebuild data"):
        try:
            initialize_database(force=True)
            st.success("Database rebuilt.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

st.markdown(f"<h1 class='page-title'>{page}</h1>", unsafe_allow_html=True)

if page=="Dashboard":
    dates=df_query("SELECT MIN(full_date) mn,MAX(full_date) mx FROM dim_date").iloc[0]
    c1,c2=st.columns(2)
    date_range=c1.date_input("Date range",(pd.to_datetime(dates.mn).date(),pd.to_datetime(dates.mx).date()))
    zone=c2.selectbox("Zone",["All zones"]+df_query("SELECT zone_name FROM dim_zone ORDER BY zone_name").zone_name.tolist())
    if isinstance(date_range,tuple) and len(date_range)==2:
        params={"start":str(date_range[0]),"end":str(date_range[1])}
        zone_filter=""
        if zone!="All zones":
            zone_filter=" AND z.zone_name=:zone"
            params["zone"]=zone
        data=df_query("""SELECT k.domain,d.full_date,SUM(k.total_value) total_value,AVG(k.avg_value) avg_value
                         FROM mv_daily_zone_kpi k JOIN dim_date d ON d.date_key=k.date_key
                         JOIN dim_zone z ON z.zone_key=k.zone_key
                         WHERE d.full_date BETWEEN :start AND :end"""+zone_filter+
                       " GROUP BY k.domain,d.full_date ORDER BY d.full_date",params)
        if not data.empty:
            totals=data.groupby("domain").total_value.sum()
            a,b,c=st.columns(3)
            a.metric("Water used",f"{totals.get('water',0):,.0f} kL")
            b.metric("Electricity used",f"{totals.get('electricity',0)/1000:,.1f} MWh")
            tr=data[data.domain=="traffic"].avg_value.mean()
            c.metric("Avg traffic",f"{tr:,.0f} vehicles/hour" if pd.notna(tr) else "—")
            charts=st.columns(3)
            palette={"water":"#2b7bba","electricity":"#e0a100","traffic":"#d1495b"}
            for col,dom in zip(charts,DOMAINS):
                sub=data[data.domain==dom]
                col.markdown(f"**{dom.title()}**")
                if not sub.empty:
                    col.line_chart(sub.set_index("full_date")[["total_value"]], height=260, color=palette[dom])
            st.markdown("**Electricity by zone**")
            st.bar_chart(df_query("""SELECT z.zone_name,SUM(f.value) total_value
                FROM fact_resource f JOIN dim_zone z ON z.zone_key=f.zone_key
                JOIN dim_date d ON d.date_key=f.date_key
                WHERE f.domain='electricity' AND d.full_date BETWEEN :start AND :end
                GROUP BY z.zone_name ORDER BY total_value DESC""", params).set_index("zone_name"), height=300, color="#0f7b6c")

elif page=="Database & ETL":
    t1,t2,t3=st.tabs(["Tables","Warehouse","ETL"])
    with t1:
        st.dataframe(df_query("""SELECT TABLE_NAME,ENGINE,TABLE_ROWS FROM information_schema.TABLES
                                 WHERE TABLE_SCHEMA=DATABASE() ORDER BY TABLE_NAME"""),hide_index=True)
        st.markdown("**Foreign keys**")
        st.dataframe(df_query("""SELECT TABLE_NAME,CONSTRAINT_NAME,REFERENCED_TABLE_NAME
                                 FROM information_schema.KEY_COLUMN_USAGE
                                 WHERE TABLE_SCHEMA=DATABASE() AND REFERENCED_TABLE_NAME IS NOT NULL
                                 ORDER BY TABLE_NAME"""),hide_index=True)
    with t2:
        st.code("dim_date  dim_time  dim_zone  dim_building  dim_sensor  dim_weather\n"
                "                  \\       |       /\n"
                "                    fact_resource\n"
                "                          |\n"
                "                   mv_daily_zone_kpi",language="text")
        if st.button("Refresh KPI summary"):
            refresh_summary()
            st.success("Refreshed.")
    with t3:
        raw_count=df_query("SELECT COUNT(*) n FROM raw_measurement").iloc[0,0]
        clean_count=df_query("SELECT COUNT(*) n FROM measurement").iloc[0,0]
        invalid=df_query("SELECT COUNT(*) n FROM raw_measurement WHERE ts IS NULL").iloc[0,0]
        a,b,c=st.columns(3)
        a.metric("Raw rows",f"{raw_count:,}")
        b.metric("Clean rows",f"{clean_count:,}")
        c.metric("Invalid timestamps",f"{invalid:,}")
        st.dataframe(df_query("""SELECT raw_id,sensor_id,ts,value FROM raw_measurement
                                 WHERE ts IS NULL OR value IS NULL OR value<0 LIMIT 15"""),hide_index=True)

elif page=="SQL Lab":
    presets={
      "Top zones by electricity":"SELECT z.zone_name,SUM(f.value) total_kwh FROM fact_resource f JOIN dim_zone z ON z.zone_key=f.zone_key WHERE f.domain='electricity' GROUP BY z.zone_name ORDER BY total_kwh DESC",
      "Daily water trend":"SELECT d.full_date,SUM(k.total_value) total_water_kl FROM mv_daily_zone_kpi k JOIN dim_date d ON d.date_key=k.date_key WHERE k.domain='water' GROUP BY d.full_date ORDER BY d.full_date",
      "Window function: rank zones per day":"SELECT d.full_date,z.zone_name,SUM(f.value) total_kwh,RANK() OVER(PARTITION BY d.full_date ORDER BY SUM(f.value) DESC) zone_rank FROM fact_resource f JOIN dim_date d ON d.date_key=f.date_key JOIN dim_zone z ON z.zone_key=f.zone_key WHERE f.domain='electricity' GROUP BY d.full_date,z.zone_name ORDER BY d.full_date,zone_rank",
      "CTE + LAG: daily water change":"WITH daily AS (SELECT date_key,SUM(value) v FROM fact_resource WHERE domain='water' GROUP BY date_key) SELECT d.full_date,daily.v,daily.v-LAG(daily.v) OVER(ORDER BY d.full_date) change_value FROM daily JOIN dim_date d ON d.date_key=daily.date_key ORDER BY d.full_date",
      "Rain impact on traffic":"SELECT CASE WHEN w.is_rainy=1 THEN 'Rainy' ELSE 'Dry' END weather,AVG(f.value) avg_vehicles FROM fact_resource f JOIN dim_weather w ON w.weather_key=f.weather_key WHERE f.domain='traffic' GROUP BY weather",
      "Top water-consuming buildings":"SELECT b.building_name,z.zone_name,SUM(f.value) total_kl FROM fact_resource f JOIN dim_building b ON b.building_key=f.building_key JOIN dim_zone z ON z.zone_key=f.zone_key WHERE f.domain='water' GROUP BY b.building_name,z.zone_name ORDER BY total_kl DESC LIMIT 10"
    }
    choice=st.selectbox("Sample query",["Custom"]+list(presets))
    sql=st.text_area("SQL",presets.get(choice,"SELECT * FROM mv_daily_zone_kpi LIMIT 20"),height=180)
    if st.button("Run SQL",type="primary"):
        cleaned = re.sub(r"--[^\n]*", "", sql).strip().rstrip(";").strip()
        forbidden = re.search(r"(?i)\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|CALL|GRANT|REVOKE|LOAD|OUTFILE|DUMPFILE)\b", cleaned)
        if not re.match(r"(?is)^(SELECT|WITH)\b", cleaned) or ";" in cleaned or forbidden:
            st.error("Only a single read-only SELECT query is allowed.")
        else:
            try:
                result=df_query(cleaned)
                st.success(f"{len(result):,} rows returned")
                st.dataframe(result,hide_index=True)
            except Exception as exc:
                st.error(str(exc))

elif page=="ML Anomaly Detection":
    domain=st.selectbox("Resource domain",DOMAINS)
    contamination=st.slider("Expected anomaly proportion",0.005,0.08,0.02,0.005)
    data=df_query("""SELECT f.sensor_key,f.date_key,f.hour_key,f.value,b.building_type,z.zone_name,
                     w.temp_c,w.rainfall_mm,ia.ts anomaly_ts
                     FROM fact_resource f JOIN dim_sensor s ON s.sensor_key=f.sensor_key
                     JOIN dim_building b ON b.building_key=f.building_key
                     JOIN dim_zone z ON z.zone_key=f.zone_key
                     JOIN dim_weather w ON w.weather_key=f.weather_key
                     LEFT JOIN injected_anomaly ia ON ia.sensor_id=f.sensor_key
                         AND ia.ts=STR_TO_DATE(CONCAT(f.date_key,' ',LPAD(f.hour_key,2,'0'),':00:00'),'%Y%m%d %H:%i:%s')
                     WHERE f.domain=:domain""",{"domain":domain})
    if len(data)>30:
        data["weekday"]=pd.to_datetime(data.date_key.astype(str),format="%Y%m%d").dt.dayofweek
        features=data[["value","hour_key","weekday","temp_c","rainfall_mm","building_type"]].copy()
        pre=ColumnTransformer([
            ("num",StandardScaler(),["value","hour_key","weekday","temp_c","rainfall_mm"]),
            ("cat",OneHotEncoder(handle_unknown="ignore"),["building_type"])
        ])
        model=Pipeline([("prep",pre),("model",IsolationForest(
            n_estimators=250,contamination=contamination,random_state=42))])
        model.fit(features)
        data["prediction"]=model.predict(features)
        data["anomaly"]=data.prediction==-1
        # Evaluate only where injected labels are available.
        labels=data.anomaly_ts.notna().astype(int)
        pred=data.anomaly.astype(int)
        a,b,c,d=st.columns(4)
        a.metric("Detected anomalies",int(pred.sum()))
        b.metric("Injected labels",int(labels.sum()))
        b2=precision_score(labels,pred,zero_division=0)
        c.metric("Precision",f"{b2:.1%}")
        c.metric("Recall",f"{recall_score(labels,pred,zero_division=0):.1%}")
        d.metric("F1-score",f"{f1_score(labels,pred,zero_division=0):.1%}")
        flagged=data[data.anomaly].copy()
        flagged["known_injected"] = flagged.anomaly_ts.notna()
        st.dataframe(flagged[["zone_name","building_type","date_key","hour_key","value","known_injected","prediction"]]
                     .sort_values("value",ascending=False).head(60),hide_index=True)
    else:
        st.warning("Not enough data.")

elif page=="ML Forecasting":
    domain=st.selectbox("Resource domain",DOMAINS)
    daily=df_query("""SELECT d.full_date,SUM(f.value) total_value,AVG(w.temp_c) avg_temp,
                      AVG(w.rainfall_mm) avg_rain
                      FROM fact_resource f JOIN dim_date d ON d.date_key=f.date_key
                      JOIN dim_weather w ON w.weather_key=f.weather_key
                      WHERE f.domain=:domain GROUP BY d.full_date ORDER BY d.full_date""",{"domain":domain})
    if len(daily)>=20:
        daily["date"]=pd.to_datetime(daily.full_date)
        daily["day_of_week"]=daily.date.dt.dayofweek
        daily["month"]=daily.date.dt.month
        daily["day_of_year"]=daily.date.dt.dayofyear
        daily["lag_1"]=daily.total_value.shift(1)
        daily["lag_7"]=daily.total_value.shift(7)
        daily["rolling_7"]=daily.total_value.shift(1).rolling(7).mean()
        train=daily.dropna().copy()
        features=["day_of_week","month","day_of_year","avg_temp","avg_rain","lag_1","lag_7","rolling_7"]
        split=min(max(10, int(len(train)*.8)), len(train)-5)
        X_train,X_test=train[features].iloc[:split],train[features].iloc[split:]
        y_train,y_test=train.total_value.iloc[:split],train.total_value.iloc[split:]
        model=RandomForestRegressor(n_estimators=250,max_depth=8,min_samples_leaf=2,random_state=42)
        model.fit(X_train,y_train)
        pred=model.predict(X_test)
        rmse=float(np.sqrt(mean_squared_error(y_test,pred)))
        a,b,c=st.columns(3)
        a.metric("MAE",f"{mean_absolute_error(y_test,pred):,.1f}")
        b.metric("RMSE",f"{rmse:,.1f}")
        c.metric("R²",f"{r2_score(y_test,pred):.3f}")
        chart=pd.DataFrame({"date":pd.to_datetime(train.date.iloc[split:]).to_numpy(),
                            "Actual":y_test.to_numpy(),"Predicted":pred})
        st.markdown("**Actual vs predicted**")
        st.line_chart(chart, x="date", y=["Actual", "Predicted"], height=340, color=["#9aa5b1", "#0f7b6c"])
        st.markdown("**Feature importance**")
        imp=pd.DataFrame({"feature":features,"importance":model.feature_importances_}).sort_values("importance",ascending=False)
        st.bar_chart(imp.set_index("feature"), color="#0f7b6c")
    else:
        st.warning("Not enough data.")

elif page=="ML Building Clusters":
    domain=st.selectbox("Resource domain",DOMAINS)
    data=df_query("""SELECT b.building_key,b.building_name,b.building_type,z.zone_name,
                     AVG(f.value) avg_hourly,MAX(f.value) peak_hourly,STDDEV_POP(f.value) variability
                     FROM fact_resource f JOIN dim_building b ON b.building_key=f.building_key
                     JOIN dim_zone z ON z.zone_key=f.zone_key
                     WHERE f.domain=:domain GROUP BY b.building_key,b.building_name,b.building_type,z.zone_name""",
                   {"domain":domain})
    if len(data)>=4:
        numeric=["avg_hourly","peak_hourly","variability"]
        X=data[numeric].fillna(0)
        scaler=StandardScaler()
        Xs=scaler.fit_transform(X)
        k=st.slider("Number of clusters",2,min(5,len(data)-1),3)
        model=KMeans(n_clusters=k,n_init=20,random_state=42)
        data["cluster"]=model.fit_predict(Xs)
        score=silhouette_score(Xs,data.cluster) if data.cluster.nunique()>1 else float("nan")
        cluster_means = data.groupby("cluster").avg_hourly.mean().sort_values()
        profile_names = {}
        for rank, cluster_id in enumerate(cluster_means.index):
            if len(cluster_means) == 2:
                label = "Lower use" if rank == 0 else "Higher use"
            elif rank == 0:
                label = "Lower use"
            elif rank == len(cluster_means)-1:
                label = "Higher use"
            else:
                label = "Moderate use"
            profile_names[int(cluster_id)] = label
        data["cluster_profile"] = data.cluster.map(profile_names)
        a,b=st.columns(2)
        a.metric("Clusters",k)
        b.metric("Silhouette score",f"{score:.3f}")
        st.dataframe(data.sort_values(["cluster","avg_hourly"],ascending=[True,False]),hide_index=True)
        st.markdown("**Cluster summary**")
        profile_summary = data.groupby(["cluster","cluster_profile"],as_index=False).agg(
            buildings=("building_key","count"), average_hourly=("avg_hourly","mean"), peak_hourly=("peak_hourly","mean"))
        st.dataframe(profile_summary, hide_index=True)
        st.scatter_chart(data,x="avg_hourly",y="peak_hourly",color="cluster_profile")
    else:
        st.warning("Not enough data.")

elif page=="Ask UrbanPulse":
    question=st.text_input("Question",
                           placeholder="Which zone uses the most electricity?")
    if st.button("Analyze",type="primary") and question.strip():
        q=question.lower()
        domain=next((d for d,terms in {
            "water":["water","kl"],"electricity":["electricity","power","energy","kwh"],
            "traffic":["traffic","vehicle","congestion"]}.items() if any(t in q for t in terms)),None)
        if not domain:
            st.warning("Mention water, electricity or traffic.")
        else:
            if "building" in q:
                query="""SELECT b.building_name,z.zone_name,SUM(f.value) total_value
                         FROM fact_resource f JOIN dim_building b ON b.building_key=f.building_key
                         JOIN dim_zone z ON z.zone_key=f.zone_key WHERE f.domain=:d
                         GROUP BY b.building_name,z.zone_name ORDER BY total_value DESC LIMIT 10"""
            elif any(t in q for t in ["hour","peak","rush"]):
                query="""SELECT hour_key,AVG(value) avg_value FROM fact_resource
                         WHERE domain=:d GROUP BY hour_key ORDER BY hour_key"""
            elif any(t in q for t in ["daily","day","trend"]):
                query="""SELECT d.full_date,SUM(k.total_value) total_value FROM mv_daily_zone_kpi k
                         JOIN dim_date d ON d.date_key=k.date_key WHERE k.domain=:d
                         GROUP BY d.full_date ORDER BY d.full_date"""
            else:
                query="""SELECT z.zone_name,SUM(k.total_value) total_value FROM mv_daily_zone_kpi k
                         JOIN dim_zone z ON z.zone_key=k.zone_key WHERE k.domain=:d
                         GROUP BY z.zone_name ORDER BY total_value DESC"""
            st.code(query,language="sql")
            result=df_query(query,{"d":domain})
            st.dataframe(result,hide_index=True)
            if not result.empty and result.shape[1]>1:
                st.bar_chart(result.set_index(result.columns[0]))

