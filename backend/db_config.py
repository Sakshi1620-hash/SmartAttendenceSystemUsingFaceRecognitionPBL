import mysql.connector

def get_connection():
    try:
        connection = mysql.connector.connect(
            host="localhost",
            user="root",          
            password="",          
            database="attendance_system"  
        )
        return connection
    except mysql.connector.Error as err:
        print(f"Database connection error: {err}")
        return None
