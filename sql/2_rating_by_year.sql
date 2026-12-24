-- Average rating each year. 2011 and 2023 are part years.
SELECT year(posted) AS year,
       count(*) AS reviews,
       round(avg(rating), 2) AS average_rating
FROM reviews
GROUP BY year
ORDER BY year;
