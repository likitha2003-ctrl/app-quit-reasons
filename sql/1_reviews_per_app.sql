-- How many reviews does each app have, and how much of the data is that?
SELECT app,
       count(*) AS reviews,
       round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS percent_of_all
FROM reviews
GROUP BY app
ORDER BY reviews DESC, app;
