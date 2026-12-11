-- Схема хранилища: три слоя (ТЗ п. 5.1)
-- Создаётся автоматически при ETL (etl/load_db.py), приведено для
-- документации и ручного развёртывания.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS clean;
CREATE SCHEMA IF NOT EXISTS mart;

-- Сырой слой: снимок источников «как есть»
CREATE TABLE IF NOT EXISTS raw.students_raw (
    student_key BIGSERIAL PRIMARY KEY,
    payload JSONB NOT NULL,
    source TEXT NOT NULL DEFAULT 'uci',
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Очищенный слой
CREATE TABLE IF NOT EXISTS clean.students_clean (
    student_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    source TEXT NOT NULL,
    age INT, medu INT, fedu INT, traveltime INT, studytime INT,
    failures INT, famrel INT, freetime INT, goout INT,
    dalc INT, walc INT, health INT, absences INT,
    g1 INT, g2 INT, g3 INT,
    school TEXT, sex TEXT, address TEXT, famsize TEXT, pstatus TEXT,
    mjob TEXT, fjob TEXT, reason TEXT, guardian TEXT,
    schoolsup TEXT, famsup TEXT, paid TEXT, activities TEXT,
    nursery TEXT, higher TEXT, internet TEXT, romantic TEXT,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (student_id, subject)
);

-- Витрина признаков для аналитики и ML
CREATE TABLE IF NOT EXISTS mart.students_mart (
    student_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    source TEXT NOT NULL,
    age INT, medu INT, fedu INT, traveltime INT, studytime INT,
    failures INT, retake_count INT,
    famrel INT, freetime INT, goout INT, dalc INT, walc INT,
    health INT, absences INT, absences_rate DOUBLE PRECISION,
    g1 INT, g2 INT, g3 INT, avg_grade DOUBLE PRECISION,
    grade_trend DOUBLE PRECISION,
    avg_weekly_clicks DOUBLE PRECISION,
    activity_regularity DOUBLE PRECISION,
    avg_session_minutes DOUBLE PRECISION,
    on_time_rate DOUBLE PRECISION,
    school TEXT, sex TEXT, address TEXT, famsize TEXT, pstatus TEXT,
    mjob TEXT, fjob TEXT, reason TEXT, guardian TEXT,
    schoolsup TEXT, famsup TEXT, paid TEXT, activities TEXT,
    nursery TEXT, higher TEXT, internet TEXT, romantic TEXT,
    risk_class TEXT NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (student_id, subject)
);

CREATE INDEX IF NOT EXISTS idx_mart_risk ON mart.students_mart (risk_class);
CREATE INDEX IF NOT EXISTS idx_mart_subject ON mart.students_mart (subject);
