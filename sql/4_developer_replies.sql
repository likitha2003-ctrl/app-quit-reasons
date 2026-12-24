-- How often do developers reply, for each star rating?
SELECT rating,
       count(*) AS reviews,
       round(100.0 * avg(CAST(replied AS INTEGER)), 1) AS replied_percent
FROM reviews
GROUP BY rating
ORDER BY rating;
