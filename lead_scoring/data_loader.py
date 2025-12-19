# data_loader.py

import pandas as pd
import mysql.connector
import os

def load_clean_leads(host=None, port=None, user=None, password=None, database=None):
    conn = mysql.connector.connect(
        host = host or os.getenv("DB_HOST", "localhost"),
        port = port or os.getenv("DB_PORT", "3306"),
        user = user or os.getenv("DB_USER", "root"),
        password = password or os.getenv("DB_PASSWORD", ""),
        database = database or os.getenv("DB_NAME", "lead_gen")
    )
    query = "SELECT * FROM clean_leads"
    df = pd.read_sql_query(query, conn)
    
    conn.close()
    return df
    
    