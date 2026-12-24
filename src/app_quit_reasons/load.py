"""Load the CSV into DuckDB and check it."""

from pathlib import Path

import duckdb

DB = Path("data/reviews.duckdb")
# Labels and models both see only this much of a review, so they judge the same text.
MAX_CHARS = 400


def load(csv: Path, db: Path = DB) -> dict[str, object]:
    """Build the `reviews` table. The pred_ columns are left out on purpose."""
    db.unlink(missing_ok=True)
    with duckdb.connect(str(db)) as con:
        con.execute(
            """
            CREATE TABLE reviews AS
            SELECT CAST(UID AS INTEGER) AS uid,
                   app_name AS app,
                   CAST(rating AS INTEGER) AS rating,
                   CAST(strptime("date", '%B %d, %Y') AS DATE) AS posted,
                   trim(coalesce(review, '')) AS review,
                   CAST(CAST(likes AS DOUBLE) AS INTEGER) AS likes,
                   (response IS NOT NULL AND trim(response) <> '') AS replied
            FROM read_csv(?, all_varchar = true, header = true)
            """,
            [str(csv)],
        )
        row = con.execute(
            """
            SELECT count(*), count(DISTINCT uid), count(DISTINCT app), min(posted), max(posted),
                   sum(CAST(review = '' AS INTEGER)),
                   sum(CAST(rating NOT BETWEEN 1 AND 5 OR rating IS NULL AS INTEGER)),
                   count(*) - count(DISTINCT (app, review, posted, rating))
            FROM reviews
            """
        ).fetchone()
        # Same words, app, day and rating: keep one copy. Longer than 20 characters to be readable.
        con.execute(
            f"""
            CREATE TABLE complaints AS
            SELECT min(uid) AS uid, app, posted, rating, left(review, {MAX_CHARS}) AS text
            FROM reviews
            WHERE rating <= 2 AND length(review) > 20
            GROUP BY app, posted, rating, review
            ORDER BY uid
            """
        )
        complaints = con.execute("SELECT count(*) FROM complaints").fetchone()[0]
    names = "rows unique_ids apps first_date last_date empty_reviews bad_ratings exact_duplicates"
    checks = {k: str(v) if "date" in k else v for k, v in zip(names.split(), row, strict=True)}
    return {**checks, "complaints_kept": complaints}


def labelling_sample(size: int = 400, db: Path = DB) -> list[tuple[int, str]]:
    """The same random reviews every time: ordered by a hash of the id."""
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute(
            "SELECT uid, text FROM complaints ORDER BY md5('label-2027-' || uid) LIMIT ?", [size]
        ).fetchall()
