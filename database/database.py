import sqlite3

conn = sqlite3.connect("signup.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users(

id INTEGER PRIMARY KEY AUTOINCREMENT,

name TEXT,

username TEXT UNIQUE,

email TEXT,

phone TEXT,

password TEXT

)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions(

id INTEGER PRIMARY KEY AUTOINCREMENT,

username TEXT,

image_name TEXT,

crop_name TEXT,

confidence REAL,

health_status TEXT

)
""")

conn.commit()

conn.close()

print("Database Created Successfully!")