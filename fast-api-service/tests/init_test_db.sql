SELECT 'CREATE DATABASE toxicity_test_db'
WHERE NOT EXISTS (
    SELECT 1
    FROM pg_database
    WHERE datname = 'toxicity_test_db'
)
\gexec