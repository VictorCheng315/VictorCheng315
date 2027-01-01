"""Replay a proposed tool call with explicit approval against a toy database."""
import sqlite3
from contextlib import closing

def run(db, proposal, approved=False):
    if not approved:
        return None
    return db.execute(proposal).fetchall()

if __name__ == "__main__":
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE orders (city TEXT, amount INTEGER)")
        db.executemany("INSERT INTO orders VALUES (?, ?)", [("LA", 25), ("LA", 15), ("NY", 30)])
        db.execute("PRAGMA query_only = ON")
        proposal = "SELECT city, SUM(amount) FROM orders GROUP BY city ORDER BY city"
        print("Proposed SQL:", proposal)
        assert run(db, proposal) is None
        print("Without approval: skipped")
        result = run(db, proposal, approved=True)
        assert result == [("LA", 40), ("NY", 30)]
        print("With approval:", result)
