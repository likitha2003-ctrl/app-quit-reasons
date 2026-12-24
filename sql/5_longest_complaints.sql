-- Which complaints are longest? Ids and lengths only, so nobody's story is copied into results.
SELECT uid, app, year(posted) AS year, rating, length(review) AS characters
FROM reviews
WHERE rating <= 2
ORDER BY characters DESC, uid
LIMIT 20;
