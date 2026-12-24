-- What share of each year's reviews gave one or two stars?
SELECT year(posted) AS year,
       count(*) FILTER (WHERE rating <= 2) AS low_star,
       round(100.0 * count(*) FILTER (WHERE rating <= 2) / count(*), 1) AS low_star_percent
FROM reviews
GROUP BY year
ORDER BY year;
