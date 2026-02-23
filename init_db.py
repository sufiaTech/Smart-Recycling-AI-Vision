import sqlite3

def init_db():
    conn = sqlite3.connect('recycling_history.db')
    cursor = conn.cursor()
    
    # Create detections table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            item_type TEXT,
            confidence_score REAL
        )
    ''')
    
    conn.commit()
    conn.close()
    print("Database 'recycling_history.db' initialized with 'detections' table.")

if __name__ == "__main__":
    init_db()
