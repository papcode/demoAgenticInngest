import psycopg

conn = psycopg.connect(
    "postgresql://postgres:postgres@localhost:5433/ragdb"
)

print("Connected!")
conn.close()