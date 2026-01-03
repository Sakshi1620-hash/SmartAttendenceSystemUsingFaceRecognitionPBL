# frontend/reports.py
import pandas as pd
from backend.db_config import get_connection
from datetime import date

def attendance_report():
    """
    Full attendance report: one row per student per date (latest attendance time)
    """
    db = get_connection()
    query = """
        SELECT a.student_id, s.name, s.roll_no, a.status, a.date, MAX(a.time) AS last_time
        FROM attendance a
        JOIN students s ON a.student_id = s.id
        GROUP BY a.student_id, a.date
        ORDER BY a.date DESC, last_time DESC
    """
    return pd.read_sql(query, db)

def daily_report():
    """
    Today's attendance report: one row per student (latest attendance)
    """
    db = get_connection()
    today = date.today().isoformat()
    query = """
        SELECT a.student_id, s.name, s.roll_no, a.status, a.date, MAX(a.time) AS last_time
        FROM attendance a
        JOIN students s ON a.student_id = s.id
        WHERE a.date = %s
        GROUP BY a.student_id
        ORDER BY last_time ASC
    """
    return pd.read_sql(query, db, params=[today])

def summary_report():
    """
    Summary report: present/absent counts per student
    """
    db = get_connection()
    query = """
        SELECT s.name, s.roll_no,
               SUM(CASE WHEN a.status='present' THEN 1 ELSE 0 END) AS present_count,
               SUM(CASE WHEN a.status='absent' THEN 1 ELSE 0 END) AS absent_count
        FROM attendance a
        JOIN students s ON a.student_id = s.id
        GROUP BY s.id, s.name, s.roll_no
        ORDER BY s.roll_no
    """
    return pd.read_sql(query, db)
