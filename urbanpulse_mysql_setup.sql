-- UrbanPulse MySQL setup notes and database-level requirements.
-- The Python app creates all normalized and warehouse tables and loads synthetic trial data.
-- Run this file in MySQL Workbench before launching the app.

CREATE DATABASE IF NOT EXISTS urbanpulse
  CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;

-- After the app has created and populated the schema, these objects are created by the app:
-- Procedure: sp_refresh_daily_kpi()
-- View:      vw_zone_resource_totals
--
-- Refresh the daily KPI summary:
-- USE urbanpulse;
-- CALL sp_refresh_daily_kpi();
--
-- Note: MySQL does not implement native materialized views. The app uses an indexed
-- summary table (mv_daily_zone_kpi) refreshed through a stored procedure.
