-- MySQL schema for the Smart Traffic Management System.
-- The app creates the database and tables automatically.
-- To do it manually:   mysql -u root -p < database/schema.sql

CREATE DATABASE IF NOT EXISTS smart_traffic;
USE smart_traffic;

CREATE TABLE IF NOT EXISTS sessions (
    id             INT AUTO_INCREMENT PRIMARY KEY,
    source         VARCHAR(255),
    started_at     DATETIME NOT NULL,
    ended_at       DATETIME NULL,
    total_vehicles INT DEFAULT 0
);

-- one row per vehicle that crossed the counting line
CREATE TABLE IF NOT EXISTS vehicle_events (
    id           BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id   INT NOT NULL,
    logged_at    DATETIME NOT NULL,
    track_id     INT,
    vehicle_type VARCHAR(20) NOT NULL,
    INDEX idx_ve_time (logged_at),
    INDEX idx_ve_session (session_id)
);

-- periodic density / congestion snapshots
CREATE TABLE IF NOT EXISTS traffic_log (
    id               BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id       INT NOT NULL,
    logged_at        DATETIME NOT NULL,
    vehicles_in_zone INT,
    avg_speed        FLOAT,
    density_pct      FLOAT,
    congestion_level VARCHAR(10),
    INDEX idx_tl_time (logged_at),
    INDEX idx_tl_session (session_id)
);

CREATE TABLE IF NOT EXISTS wrong_way_events (
    id            BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id    INT NOT NULL,
    logged_at     DATETIME NOT NULL,
    track_id      INT,
    vehicle_type  VARCHAR(20),
    snapshot_path VARCHAR(255),
    INDEX idx_ww_session (session_id)
);
